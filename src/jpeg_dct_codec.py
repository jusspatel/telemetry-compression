"""
1. JPEG-Style Per-Frequency Bit-Packing Codec for F1 Telemetry.

Upgrades src/spectral_codec.py by replacing uniform 8-bit AC DCT coefficients
with frequency-banded quantization and true bit-level packing (no wasted bits):
  - Low frequencies  (big corner shapes):   8 bits per coefficient
  - Mid frequencies  (transitions):         5 bits per coefficient
  - High frequencies (fine gear/edge info): 3 or 4 bits per coefficient

Each band gets its own float16 scale so small high-frequency waves keep useful
resolution instead of getting wiped out by the huge wave-1 amplitude.
Discrete Brake and nGear still use exact lossless change-point event coding.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np
from scipy.fft import dct, idct

from src.config import CHANNELS, WINDOW_SIZE
from src.spectral_codec import (
    _pack_binary_events,
    _pack_int_events,
    _pack_sparse_residual,
    _unpack_binary_events,
    _unpack_int_events,
    _unpack_sparse_residual,
)


class _BitWriter:
    """Packs arbitrary unsigned integers (1..16 bits) tightly into bytes."""

    def __init__(self) -> None:
        self._buf = bytearray()
        self._acc = 0
        self._nbits = 0

    def write(self, value: int, nbits: int) -> None:
        mask = (1 << nbits) - 1
        self._acc = (self._acc << nbits) | (value & mask)
        self._nbits += nbits
        while self._nbits >= 8:
            self._nbits -= 8
            self._buf.append((self._acc >> self._nbits) & 0xFF)
            self._acc &= (1 << self._nbits) - 1

    def finish(self) -> bytes:
        if self._nbits > 0:
            self._buf.append((self._acc << (8 - self._nbits)) & 0xFF)
            self._acc = 0
            self._nbits = 0
        return bytes(self._buf)


class _BitReader:
    """Unpacks unsigned integers written by _BitWriter."""

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._pos = 0
        self._acc = 0
        self._nbits = 0

    def read(self, nbits: int) -> int:
        while self._nbits < nbits:
            self._acc = (self._acc << 8) | self._data[self._pos]
            self._pos += 1
            self._nbits += 8
        self._nbits -= nbits
        val = (self._acc >> self._nbits) & ((1 << nbits) - 1)
        self._acc &= (1 << self._nbits) - 1
        return val


# Default JPEG-inspired band definitions: list of (end_mode_inclusive, bits_per_coeff)
# AC modes start at index 1; band 0 covers modes [1..b0], band 1 covers [b0+1..b1], etc.
DEFAULT_BANDS_SPEED: tuple[tuple[int, int], ...] = ((6, 8), (16, 5))
DEFAULT_BANDS_RPM: tuple[tuple[int, int], ...] = ((8, 8), (24, 5), (52, 3))
DEFAULT_BANDS_THROTTLE: tuple[tuple[int, int], ...] = ((8, 8), (20, 5), (32, 4))


@dataclass
class JpegCodecConfig:
    k_speed: int = 16
    k_rpm: int = 52
    k_throttle: int = 32
    throttle_top_r: int = 8
    bands_speed: tuple[tuple[int, int], ...] = field(default_factory=lambda: DEFAULT_BANDS_SPEED)
    bands_rpm: tuple[tuple[int, int], ...] = field(default_factory=lambda: DEFAULT_BANDS_RPM)
    bands_throttle: tuple[tuple[int, int], ...] = field(default_factory=lambda: DEFAULT_BANDS_THROTTLE)
    seq_len: int = WINDOW_SIZE
    use_physics_bounds: bool = True


def _slice_bands(k: int, bands: tuple[tuple[int, int], ...]) -> list[tuple[int, int, int]]:
    """Convert cumulative band spec into concrete (start, end_excl, nbits) slices for AC modes 1..k-1."""
    out: list[tuple[int, int, int]] = []
    start = 1
    for end_incl, nbits in bands:
        if start >= k:
            break
        end_excl = min(end_incl + 1, k)
        if end_excl > start:
            out.append((start, end_excl, nbits))
            start = end_excl
    if start < k:
        last_bits = bands[-1][1] if bands else 4
        out.append((start, k, last_bits))
    return out


def _pack_banded_channel(x: np.ndarray, k: int, bands: tuple[tuple[int, int], ...]) -> bytes:
    seq_len = len(x)
    coeffs = dct(x.astype(np.float32), type=2, norm="ortho")[:k]
    dc_mean = np.float16(coeffs[0] / np.sqrt(seq_len))
    slices = _slice_bands(k, bands)

    # Store mean + per-band float16 scales first (byte-aligned), then bit-packed signed ints
    scales: list[float] = []
    bw = _BitWriter()
    for start, end_excl, nbits in slices:
        seg = coeffs[start:end_excl]
        q_max = (1 << (nbits - 1)) - 1  # symmetric signed range [-q_max, +q_max]
        max_abs = float(np.max(np.abs(seg)))
        scale = float(np.float16(max_abs / q_max)) if (max_abs > 1e-8 and q_max > 0) else 1.0
        if scale == 0.0:
            scale = 1.0
        scales.append(scale)
        q = np.clip(np.rint(seg / scale), -q_max, q_max).astype(np.int32)
        bias = q_max  # shift signed [-q_max, +q_max] into unsigned [0, 2*q_max]
        for val in q:
            bw.write(int(val) + bias, nbits)

    packed_bits = bw.finish()
    header = struct.pack(f"<eB{len(scales)}e", float(dc_mean), len(scales), *scales)
    return struct.pack("<H", len(header) + len(packed_bits)) + header + packed_bits


def _unpack_banded_channel(buf: bytes, offset: int, seq_len: int, k: int, bands: tuple[tuple[int, int], ...]) -> tuple[np.ndarray, int]:
    (chunk_len,) = struct.unpack_from("<H", buf, offset)
    offset += 2
    chunk = buf[offset : offset + chunk_len]
    offset += chunk_len

    dc_mean, n_scales = struct.unpack_from("<eB", chunk, 0)
    scales = struct.unpack_from(f"<{n_scales}e", chunk, 3)
    bit_offset = 3 + 2 * n_scales
    br = _BitReader(chunk[bit_offset:])

    coeffs = np.zeros(seq_len, dtype=np.float32)
    coeffs[0] = float(dc_mean) * float(np.sqrt(seq_len))

    slices = _slice_bands(k, bands)
    for (start, end_excl, nbits), scale in zip(slices, scales):
        q_max = (1 << (nbits - 1)) - 1
        for idx in range(start, end_excl):
            u = br.read(nbits)
            coeffs[idx] = float(u - q_max) * float(scale)

    return idct(coeffs, type=2, norm="ortho").astype(np.float32), offset


def _pack_band_spec(bands: tuple[tuple[int, int], ...]) -> bytes:
    out = bytearray([len(bands)])
    for end_incl, nbits in bands:
        out.append(int(end_incl) & 0xFF)
        out.append(int(nbits) & 0xFF)
    return bytes(out)


def _unpack_band_spec(buf: bytes, offset: int) -> tuple[tuple[tuple[int, int], ...], int]:
    n = buf[offset]
    offset += 1
    bands = []
    for _ in range(n):
        end_incl = buf[offset]
        nbits = buf[offset + 1]
        offset += 2
        bands.append((end_incl, nbits))
    return tuple(bands), offset


def encode_jpeg_window(window: np.ndarray, cfg: JpegCodecConfig | None = None, include_band_table: bool = False) -> bytes:
    """
    Encode a (seq_len, 5) window using banded JPEG-style DCT bit-packing.

    Note: In a real system the fixed quantization band table is shared once
    between car and pit wall (like JPEG's standard table, 0 bytes per window).
    Set include_band_table=True only if transmitting custom tables per packet.
    """
    cfg = cfg or JpegCodecConfig()
    if window.shape != (cfg.seq_len, len(CHANNELS)):
        raise ValueError(f"Expected shape ({cfg.seq_len}, {len(CHANNELS)}), got {window.shape}")

    flags = (1 if cfg.use_physics_bounds else 0) | (2 if include_band_table else 0)
    header = struct.pack("<HBBBBB", cfg.seq_len, cfg.k_speed, cfg.k_rpm, cfg.k_throttle, cfg.throttle_top_r, flags)
    if include_band_table:
        header += _pack_band_spec(cfg.bands_speed) + _pack_band_spec(cfg.bands_rpm) + _pack_band_spec(cfg.bands_throttle)

    s_idx = CHANNELS.index("Speed")
    r_idx = CHANNELS.index("RPM")
    t_idx = CHANNELS.index("Throttle")
    b_idx = CHANNELS.index("Brake")
    g_idx = CHANNELS.index("nGear")

    p_speed = _pack_banded_channel(window[:, s_idx], cfg.k_speed, cfg.bands_speed)
    p_rpm = _pack_banded_channel(window[:, r_idx], cfg.k_rpm, cfg.bands_rpm)
    p_thr = _pack_banded_channel(window[:, t_idx], cfg.k_throttle, cfg.bands_throttle)

    if cfg.throttle_top_r > 0:
        rec_t, _ = _unpack_banded_channel(p_thr, 0, cfg.seq_len, cfg.k_throttle, cfg.bands_throttle)
        if cfg.use_physics_bounds:
            rec_t = np.clip(rec_t, 0.0, 100.0)
        p_t_res = _pack_sparse_residual(window[:, t_idx].astype(np.float32), rec_t, cfg.throttle_top_r)
    else:
        p_t_res = b""

    p_brake = _pack_binary_events(window[:, b_idx])
    p_gear = _pack_int_events(window[:, g_idx])
    return header + p_speed + p_rpm + p_thr + p_t_res + p_brake + p_gear


def decode_jpeg_window(payload: bytes, cfg: JpegCodecConfig | None = None) -> np.ndarray:
    """Decode a payload produced by encode_jpeg_window back into (seq_len, 5) float32."""
    seq_len, k_s, k_r, k_t, top_r, flags = struct.unpack_from("<HBBBBB", payload, 0)
    offset = 7
    use_bounds = bool(flags & 1)
    has_table = bool(flags & 2)

    if has_table:
        b_s, offset = _unpack_band_spec(payload, offset)
        b_r, offset = _unpack_band_spec(payload, offset)
        b_t, offset = _unpack_band_spec(payload, offset)
    else:
        ref = cfg or JpegCodecConfig()
        b_s, b_r, b_t = ref.bands_speed, ref.bands_rpm, ref.bands_throttle

    speed, offset = _unpack_banded_channel(payload, offset, seq_len, k_s, b_s)
    rpm, offset = _unpack_banded_channel(payload, offset, seq_len, k_r, b_r)
    throttle, offset = _unpack_banded_channel(payload, offset, seq_len, k_t, b_t)
    if use_bounds:
        throttle = np.clip(throttle, 0.0, 100.0)

    if top_r > 0:
        patch, offset = _unpack_sparse_residual(payload, offset, top_r, seq_len)
        throttle = throttle + patch
        if use_bounds:
            throttle = np.clip(throttle, 0.0, 100.0)
    if use_bounds:
        throttle = np.where(throttle <= 2.5, 0.0, throttle)
        throttle = np.where(throttle >= 97.5, 100.0, throttle)

    brake, offset = _unpack_binary_events(payload, offset, seq_len)
    gear, offset = _unpack_int_events(payload, offset, seq_len)

    if use_bounds:
        speed = np.clip(speed, 0.0, 400.0)
        rpm = np.clip(rpm, 0.0, 18000.0)

    out = np.empty((seq_len, len(CHANNELS)), dtype=np.float32)
    out[:, CHANNELS.index("Speed")] = speed
    out[:, CHANNELS.index("RPM")] = rpm
    out[:, CHANNELS.index("Throttle")] = throttle
    out[:, CHANNELS.index("Brake")] = brake
    out[:, CHANNELS.index("nGear")] = gear
    return out
