"""
Lossless rANS (Range Asymmetric Numeral Systems) Entropy Coder on top of JPEG-DCT.

Replaces fixed-width bit-packing of the quantized AC DCT coefficients with a
single byte-renormalized rANS bitstream (Fabian Giesen's standard uint32 layout).

Because it is 100% lossless over JPEG-DCT's quantized integers:
  - PSNR is BIT-FOR-BIT IDENTICAL to JPEG-DCT.
  - Small coefficients (0, +-1, +-2) cost ~1-2 bits instead of a fixed 3-8 bits.
  - Frequency tables are Laplace-smoothed (min count = 1) so unseen tracks like
    Monaco can never hit a zero-probability symbol.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np
from scipy.fft import dct, idct

from src.config import CHANNELS, WINDOW_SIZE
from src.jpeg_dct_codec import (
    DEFAULT_BANDS_RPM,
    DEFAULT_BANDS_SPEED,
    DEFAULT_BANDS_THROTTLE,
    _slice_bands,
)
from src.spectral_codec import (
    _pack_binary_events,
    _pack_int_events,
    _pack_sparse_residual,
    _unpack_binary_events,
    _unpack_int_events,
    _unpack_sparse_residual,
)

SCALE_BITS = 12
SCALE_TOTAL = 1 << SCALE_BITS  # 4096
RANS_BYTE_L = 1 << 23          # Standard byte-renormalized uint32 lower bound


class RANSTable:
    """Normalized integer frequency table summing strictly to SCALE_TOTAL (4096)."""

    def __init__(self, counts: np.ndarray) -> None:
        counts = np.maximum(counts.astype(np.int64), 1)  # Laplace smoothing
        n_syms = len(counts)
        if n_syms > SCALE_TOTAL:
            raise ValueError(f"Alphabet size {n_syms} exceeds SCALE_TOTAL {SCALE_TOTAL}")

        # Scale proportionally to SCALE_TOTAL while keeping every symbol >= 1
        scaled = np.maximum(np.rint(counts * (SCALE_TOTAL / counts.sum())).astype(np.int64), 1)
        diff = int(SCALE_TOTAL - scaled.sum())
        # Adjust the most frequent symbol(s) so sum == SCALE_TOTAL exactly
        order = np.argsort(-scaled)
        i = 0
        while diff != 0:
            idx = int(order[i % n_syms])
            if diff > 0:
                scaled[idx] += 1
                diff -= 1
            elif scaled[idx] > 1:
                scaled[idx] -= 1
                diff += 1
            i += 1

        self.freq = scaled.astype(np.int32)
        self.cum = np.zeros(n_syms, dtype=np.int32)
        self.cum[1:] = np.cumsum(self.freq[:-1])

        # O(1) decode lookup table: slot in [0..4095] -> symbol id
        self.slot_to_sym = np.empty(SCALE_TOTAL, dtype=np.int32)
        for s in range(n_syms):
            start = int(self.cum[s])
            end = start + int(self.freq[s])
            self.slot_to_sym[start:end] = s


def rans_encode(symbols: list[tuple[int, RANSTable]]) -> bytes:
    """
    Encode a sequence of (symbol_id, table) pairs into a compact byte stream.
    rANS is LIFO, so symbols are processed in reverse order and read forward on decode.
    """
    state = RANS_BYTE_L
    out = bytearray()

    for sym, tab in reversed(symbols):
        f = int(tab.freq[sym])
        c = int(tab.cum[sym])
        # Renormalize so updated state stays inside uint32 bounds
        x_max = ((RANS_BYTE_L >> SCALE_BITS) << 8) * f
        while state >= x_max:
            out.append(state & 0xFF)
            state >>= 8
        state = (state // f) * SCALE_TOTAL + (state % f) + c

    # Final 4-byte state header + reversed emitted bytes
    out.reverse()
    return struct.pack("<I", state) + bytes(out)


def rans_decode(data: bytes, tables: list[RANSTable]) -> list[int]:
    """Decode len(tables) symbols from a byte stream produced by rans_encode."""
    (state,) = struct.unpack_from("<I", data, 0)
    pos = 4
    n_bytes = len(data)
    decoded: list[int] = []

    for tab in tables:
        slot = state & (SCALE_TOTAL - 1)
        sym = int(tab.slot_to_sym[slot])
        decoded.append(sym)
        f = int(tab.freq[sym])
        c = int(tab.cum[sym])
        state = f * (state >> SCALE_BITS) + (slot - c)
        while state < RANS_BYTE_L and pos < n_bytes:
            state = (state << 8) | data[pos]
            pos += 1

    return decoded


@dataclass
class RANSJpegConfig:
    k_speed: int = 16
    k_rpm: int = 52
    k_throttle: int = 32
    throttle_top_r: int = 8
    bands_speed: tuple[tuple[int, int], ...] = field(default_factory=lambda: DEFAULT_BANDS_SPEED)
    bands_rpm: tuple[tuple[int, int], ...] = field(default_factory=lambda: DEFAULT_BANDS_RPM)
    bands_throttle: tuple[tuple[int, int], ...] = field(default_factory=lambda: DEFAULT_BANDS_THROTTLE)
    seq_len: int = WINDOW_SIZE
    use_physics_bounds: bool = True


def _quantize_channel_banded(x: np.ndarray, k: int, bands: tuple[tuple[int, int], ...]):
    """Return (dc_mean_f16, scales_list, list of (unsigned_sym, nbits, q_max))."""
    seq_len = len(x)
    coeffs = dct(x.astype(np.float32), type=2, norm="ortho")[:k]
    dc_mean = float(np.float16(coeffs[0] / np.sqrt(seq_len)))
    slices = _slice_bands(k, bands)

    scales: list[float] = []
    syms: list[tuple[int, int]] = []  # (unsigned_sym, nbits)
    for start, end_excl, nbits in slices:
        seg = coeffs[start:end_excl]
        q_max = (1 << (nbits - 1)) - 1
        max_abs = float(np.max(np.abs(seg)))
        scale = float(np.float16(max_abs / q_max)) if (max_abs > 1e-8 and q_max > 0) else 1.0
        if scale == 0.0:
            scale = 1.0
        scales.append(scale)
        q = np.clip(np.rint(seg / scale), -q_max, q_max).astype(np.int32)
        for val in q:
            syms.append((int(val) + q_max, nbits))
    return dc_mean, scales, syms


def _reconstruct_channel_banded(dc_mean: float, scales: list[float], syms: list[int], seq_len: int, k: int, bands: tuple[tuple[int, int], ...]) -> np.ndarray:
    coeffs = np.zeros(seq_len, dtype=np.float32)
    coeffs[0] = float(dc_mean) * float(np.sqrt(seq_len))
    slices = _slice_bands(k, bands)
    pos = 0
    for (start, end_excl, nbits), scale in zip(slices, scales):
        q_max = (1 << (nbits - 1)) - 1
        for idx in range(start, end_excl):
            coeffs[idx] = float(syms[pos] - q_max) * float(scale)
            pos += 1
    return idct(coeffs, type=2, norm="ortho").astype(np.float32)


def fit_rans_tables(windows: list[np.ndarray], cfg: RANSJpegConfig | None = None) -> dict[int, RANSTable]:
    """
    Build one shared rANS probability table per band bit-width (nbits) from
    training windows. Tiny (< 1 KB total) and Laplace-smoothed for unseen tracks.
    """
    cfg = cfg or RANSJpegConfig()
    histograms: dict[int, np.ndarray] = {}

    def add_bits(nbits: int, sym: int) -> None:
        if nbits not in histograms:
            q_max = (1 << (nbits - 1)) - 1
            histograms[nbits] = np.ones(2 * q_max + 1, dtype=np.int64)  # Laplace init
        histograms[nbits][sym] += 1

    ch_specs = [
        (CHANNELS.index("Speed"), cfg.k_speed, cfg.bands_speed),
        (CHANNELS.index("RPM"), cfg.k_rpm, cfg.bands_rpm),
        (CHANNELS.index("Throttle"), cfg.k_throttle, cfg.bands_throttle),
    ]
    for w in windows:
        w32 = w.astype(np.float32)
        for ch_i, k, bands in ch_specs:
            _, _, syms = _quantize_channel_banded(w32[:, ch_i], k, bands)
            for sym, nbits in syms:
                add_bits(nbits, sym)

    return {nbits: RANSTable(counts) for nbits, counts in histograms.items()}


def encode_rans_jpeg_window(window: np.ndarray, tables: dict[int, RANSTable], cfg: RANSJpegConfig | None = None) -> bytes:
    """Encode a (seq_len, 5) window using JPEG-DCT + lossless rANS over all AC symbols."""
    cfg = cfg or RANSJpegConfig()
    s_i, r_i, t_i = CHANNELS.index("Speed"), CHANNELS.index("RPM"), CHANNELS.index("Throttle")
    b_i, g_i = CHANNELS.index("Brake"), CHANNELS.index("nGear")

    dc_s, sc_s, syms_s = _quantize_channel_banded(window[:, s_i], cfg.k_speed, cfg.bands_speed)
    dc_r, sc_r, syms_r = _quantize_channel_banded(window[:, r_i], cfg.k_rpm, cfg.bands_rpm)
    dc_t, sc_t, syms_t = _quantize_channel_banded(window[:, t_i], cfg.k_throttle, cfg.bands_throttle)

    # Single shared rANS stream across all 3 channels (saves 8 bytes of state headers!)
    all_pairs = [(sym, tables[nbits]) for (sym, nbits) in (syms_s + syms_r + syms_t)]
    rans_bytes = rans_encode(all_pairs)

    # Header + per-channel DC & band scales
    flags = 1 if cfg.use_physics_bounds else 0
    header = struct.pack("<HBBBBB", cfg.seq_len, cfg.k_speed, cfg.k_rpm, cfg.k_throttle, cfg.throttle_top_r, flags)
    meta = b""
    for dc, sc in ((dc_s, sc_s), (dc_r, sc_r), (dc_t, sc_t)):
        meta += struct.pack(f"<eB{len(sc)}e", dc, len(sc), *sc)

    rans_block = struct.pack("<H", len(rans_bytes)) + rans_bytes

    if cfg.throttle_top_r > 0:
        t_ints = [s for (s, _) in syms_t]
        rec_t = _reconstruct_channel_banded(dc_t, sc_t, t_ints, cfg.seq_len, cfg.k_throttle, cfg.bands_throttle)
        if cfg.use_physics_bounds:
            rec_t = np.clip(rec_t, 0.0, 100.0)
        p_t_res = _pack_sparse_residual(window[:, t_i].astype(np.float32), rec_t, cfg.throttle_top_r)
    else:
        p_t_res = b""

    p_brake = _pack_binary_events(window[:, b_i])
    p_gear = _pack_int_events(window[:, g_i])
    return header + meta + rans_block + p_t_res + p_brake + p_gear


def decode_rans_jpeg_window(payload: bytes, tables: dict[int, RANSTable], cfg: RANSJpegConfig | None = None) -> np.ndarray:
    """Decode a payload produced by encode_rans_jpeg_window back into (seq_len, 5) float32."""
    cfg = cfg or RANSJpegConfig()
    seq_len, k_s, k_r, k_t, top_r, flags = struct.unpack_from("<HBBBBB", payload, 0)
    offset = 7
    use_bounds = bool(flags & 1)

    dcs: list[float] = []
    scs: list[list[float]] = []
    for _ in range(3):
        dc, n_sc = struct.unpack_from("<eB", payload, offset)
        offset += 3
        sc = list(struct.unpack_from(f"<{n_sc}e", payload, offset))
        offset += 2 * n_sc
        dcs.append(float(dc))
        scs.append([float(v) for v in sc])

    (rans_len,) = struct.unpack_from("<H", payload, offset)
    offset += 2
    rans_bytes = payload[offset : offset + rans_len]
    offset += rans_len

    # Build exact table order matching encoder
    tab_seq: list[RANSTable] = []
    counts: list[int] = []
    for k, bands in ((k_s, cfg.bands_speed), (k_r, cfg.bands_rpm), (k_t, cfg.bands_throttle)):
        c = 0
        for start, end_excl, nbits in _slice_bands(k, bands):
            tab = tables[nbits]
            n = end_excl - start
            tab_seq.extend([tab] * n)
            c += n
        counts.append(c)

    decoded = rans_decode(rans_bytes, tab_seq)
    s_syms = decoded[: counts[0]]
    r_syms = decoded[counts[0] : counts[0] + counts[1]]
    t_syms = decoded[counts[0] + counts[1] :]

    speed = _reconstruct_channel_banded(dcs[0], scs[0], s_syms, seq_len, k_s, cfg.bands_speed)
    rpm = _reconstruct_channel_banded(dcs[1], scs[1], r_syms, seq_len, k_r, cfg.bands_rpm)
    throttle = _reconstruct_channel_banded(dcs[2], scs[2], t_syms, seq_len, k_t, cfg.bands_throttle)

    if use_bounds:
        throttle = np.clip(throttle, 0.0, 100.0)
    if top_r > 0:
        patch, offset = _unpack_sparse_residual(payload, offset, top_r, seq_len)
        throttle = throttle + patch
        if use_bounds:
            throttle = np.clip(throttle, 0.0, 100.0)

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
