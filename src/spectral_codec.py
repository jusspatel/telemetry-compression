"""
Option 2: True Temporal Spectral Compression Codec for F1 Telemetry.

Decomposes each 128-timestep window by physical signal class:
  1. Continuous inertial channels (Speed, RPM, Throttle):
       - Projected onto a fixed orthonormal spectral basis (DCT-II default, or
         Hankel eigenvectors from STU for direct ablation).
       - Only the top-K coefficients are transmitted (DC as float16, AC modes
         as int8 with a shared float16 scale), giving true temporal compression
         (e.g. 128 -> 16 steps).
       - Optional sparse residual spikes (top-r) for sharp Throttle cliffs.
  2. Discrete event channels (Brake, nGear):
       - Exact change-point (event) encoding: (initial value, change indices,
         new values). Eliminates all blurring/ringing on step transitions.

Produces real self-describing byte payloads so compression ratios are measured
directly from len(encode(w)) and len(zlib.compress(encode(w))).
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass

import numpy as np

from src.config import CHANNELS, WINDOW_SIZE

_TWIDDLE_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _dct_twiddles(n: int) -> tuple[np.ndarray, np.ndarray]:
    pair = _TWIDDLE_CACHE.get(n)
    if pair is None:
        k = np.arange(n, dtype=np.float64)
        ang = np.pi * k / (2.0 * n)
        pair = (np.exp(-1j * ang), np.exp(1j * ang))
        _TWIDDLE_CACHE[n] = pair
    return pair


def dct(x: np.ndarray, type: int = 2, norm: str = "ortho") -> np.ndarray:
    """Pure-NumPy orthonormal DCT-II (matches scipy.fft.dct to ~1e-15, zero SciPy dependency)."""
    if type != 2 or norm != "ortho":
        raise ValueError("Only type=2, norm='ortho' is implemented.")
    arr = np.asarray(x, dtype=np.float64)
    n = arr.shape[0]
    if n == 1:
        return arr.copy()
    if n % 2 != 0:
        idx = np.arange(n, dtype=np.float64)
        basis = np.cos(np.pi * np.outer(idx, idx + 0.5) / n)
        out = basis @ arr
        out *= np.sqrt(2.0 / n)
        out[0] /= np.sqrt(2.0)
        return out
    tw_fwd, _ = _dct_twiddles(n)
    y = np.empty(n, dtype=np.float64)
    half = n // 2
    y[:half] = arr[0::2]
    y[half:] = arr[1::2][::-1]
    out = np.real(np.fft.fft(y) * tw_fwd) * np.sqrt(2.0 / n)
    out[0] /= np.sqrt(2.0)
    return out


def idct(X: np.ndarray, type: int = 2, norm: str = "ortho") -> np.ndarray:
    """Pure-NumPy orthonormal IDCT-II (matches scipy.fft.idct to ~1e-15, zero SciPy dependency)."""
    if type != 2 or norm != "ortho":
        raise ValueError("Only type=2, norm='ortho' is implemented.")
    arr = np.asarray(X, dtype=np.float64)
    n = arr.shape[0]
    if n == 1:
        return arr.copy()
    if n % 2 != 0:
        idx = np.arange(n, dtype=np.float64)
        basis = np.cos(np.pi * np.outer(idx, idx + 0.5) / n)
        s = arr.copy()
        s[0] /= np.sqrt(2.0)
        return (basis.T @ s) * np.sqrt(2.0 / n)
    _, tw_inv = _dct_twiddles(n)
    s = arr.copy()
    s[0] /= np.sqrt(2.0)
    v = np.real(np.fft.ifft(s * tw_inv)) * np.sqrt(2.0 * n)
    out = np.empty(n, dtype=np.float64)
    half = n // 2
    out[0::2] = v[:half]
    out[1::2] = v[half:][::-1]
    return out

BASIS_DCT = 0
BASIS_HANKEL = 1

_BASIS_NAME_TO_ID = {"dct": BASIS_DCT, "hankel": BASIS_HANKEL}
_BASIS_ID_TO_NAME = {BASIS_DCT: "dct", BASIS_HANKEL: "hankel"}

# Precompute orthonormal Hankel eigenvector basis cached by seq_len
_HANKEL_CACHE: dict[int, np.ndarray] = {}


def _get_hankel_basis(seq_len: int) -> np.ndarray:
    """Return full orthonormal Hankel eigenvector matrix Phi of shape (L, L), descending."""
    if seq_len not in _HANKEL_CACHE:
        idx = np.arange(1, seq_len + 1, dtype=np.float64)
        s = idx[:, None] + idx[None, :]
        hankel = 2.0 / (s ** 3 - s)
        _, eigvecs = np.linalg.eigh(hankel)
        _HANKEL_CACHE[seq_len] = eigvecs[:, ::-1].astype(np.float32)
    return _HANKEL_CACHE[seq_len]


# Default approximate F1 gear ratios (RPM per km/h) for fallback if not calibrated.
# Index 0 is neutral (0.0); indices 1..8 are gears 1..8.
DEFAULT_F1_GEAR_RATIOS = np.array(
    [0.0, 115.0, 88.0, 70.0, 58.0, 49.0, 43.0, 38.5, 34.5],
    dtype=np.float32,
)

FLAG_PHYSICS_BOUNDS = 1 << 0
FLAG_GEAR_RATIO_RPM = 1 << 1
FLAG_THROTTLE_RLE = 1 << 2


def fit_gear_ratios(windows: list[np.ndarray]) -> np.ndarray:
    """
    Estimate per-gear mechanical RPM/Speed ratios from telemetry windows using
    robust medians (ignores clutch slip, shift spikes, and stationary samples).

    Returns array of shape (9,) where index g is ratio for nGear == g.
    """
    ratios = DEFAULT_F1_GEAR_RATIOS.copy()
    if not windows:
        return ratios

    stacked = np.concatenate(windows, axis=0)
    speed = stacked[:, CHANNELS.index("Speed")]
    rpm = stacked[:, CHANNELS.index("RPM")]
    gear = np.rint(stacked[:, CHANNELS.index("nGear")]).astype(np.int32)

    for g in range(1, 9):
        mask = (gear == g) & (speed > 20.0) & (rpm > 3000.0)
        if np.sum(mask) >= 10:
            ratios[g] = float(np.median(rpm[mask] / speed[mask]))
    return ratios


def _compute_rpm_baseline(speed: np.ndarray, gear: np.ndarray, gear_ratios: np.ndarray) -> np.ndarray:
    g_idx = np.clip(np.rint(gear).astype(np.int32), 0, len(gear_ratios) - 1)
    return (gear_ratios[g_idx] * speed).astype(np.float32)


@dataclass
class CodecConfig:
    basis: str = "dct"  # "dct" or "hankel"
    k_speed: int = 16
    k_rpm: int = 16
    k_throttle: int = 28
    throttle_top_r: int = 0  # optional sparse residual spikes for Throttle cliffs (DCT mode)
    throttle_mode: str = "dct"  # "dct" or "rle"
    throttle_q_step: int = 2  # quantization step in % for RLE mode (1 = exact integer %)
    use_gear_ratio_rpm: bool = False  # predict RPM from Speed * ratio[nGear], code residual only
    seq_len: int = WINDOW_SIZE
    use_physics_bounds: bool = True

    def validate(self) -> None:
        if self.basis not in _BASIS_NAME_TO_ID:
            raise ValueError(f"Unknown basis '{self.basis}'. Use 'dct' or 'hankel'.")
        if self.throttle_mode not in ("dct", "rle"):
            raise ValueError(f"Unknown throttle_mode '{self.throttle_mode}'. Use 'dct' or 'rle'.")
        for name, k in (("k_speed", self.k_speed), ("k_rpm", self.k_rpm), ("k_throttle", self.k_throttle)):
            if not (1 <= k <= self.seq_len):
                raise ValueError(f"{name}={k} must be in [1, {self.seq_len}]")
        if not (0 <= self.throttle_top_r <= self.seq_len):
            raise ValueError(f"throttle_top_r={self.throttle_top_r} must be in [0, {self.seq_len}]")
        if not (1 <= self.throttle_q_step <= 25):
            raise ValueError(f"throttle_q_step={self.throttle_q_step} must be in [1, 25]")


def _forward_spectral(x: np.ndarray, basis_id: int, k: int) -> np.ndarray:
    """Return top-K spectral coefficients (float32)."""
    if basis_id == BASIS_DCT:
        return dct(x, type=2, norm="ortho")[:k].astype(np.float32)
    phi_k = _get_hankel_basis(len(x))[:, :k]  # (L, K)
    return (x.astype(np.float64) @ phi_k).astype(np.float32)


def _inverse_spectral(coeffs: np.ndarray, seq_len: int, basis_id: int) -> np.ndarray:
    """Reconstruct length-L signal from top-K spectral coefficients."""
    k = len(coeffs)
    if basis_id == BASIS_DCT:
        padded = np.zeros(seq_len, dtype=np.float32)
        padded[:k] = coeffs
        return idct(padded, type=2, norm="ortho").astype(np.float32)
    phi_k = _get_hankel_basis(seq_len)[:, :k]  # (L, K)
    return (coeffs.astype(np.float64) @ phi_k.T).astype(np.float32)


def _pack_spectral_channel(x: np.ndarray, basis_id: int, k: int, use_dc_split: bool) -> bytes:
    """
    Pack a continuous channel's top-K spectral coefficients:
      - If use_dc_split (DCT): store DC/sqrt(L) (= channel mean, avoids float16
        overflow on high-RPM windows since sqrt(128)*12000 > 65504) as float16,
        and AC modes 1..K-1 as int8 + float16 scale.
      - Otherwise (Hankel): subtract mean as float16 and quantize all K modes as
        int8 + float16 scale.
    """
    seq_len = len(x)
    if use_dc_split:
        coeffs = _forward_spectral(x, basis_id, k)
        dc_mean = np.float16(coeffs[0] / np.sqrt(seq_len))
        ac = coeffs[1:]
        if ac.size == 0:
            return struct.pack("<e", float(dc_mean))
        max_abs = float(np.max(np.abs(ac)))
        scale = np.float16(max_abs / 127.0) if max_abs > 1e-8 else np.float16(1.0)
        q = np.clip(np.rint(ac / float(scale)), -127, 127).astype(np.int8)
        return struct.pack("<ee", float(dc_mean), float(scale)) + q.tobytes()

    # Non-DCT (Hankel): subtract mean first so coefficients stay well-scaled
    mean_val = np.float16(np.mean(x))
    coeffs_c = _forward_spectral(x - float(mean_val), basis_id, k)
    max_abs = float(np.max(np.abs(coeffs_c)))
    scale = np.float16(max_abs / 127.0) if max_abs > 1e-8 else np.float16(1.0)
    q = np.clip(np.rint(coeffs_c / float(scale)), -127, 127).astype(np.int8)
    return struct.pack("<ee", float(mean_val), float(scale)) + q.tobytes()


def _unpack_spectral_channel(buf: bytes, offset: int, seq_len: int, basis_id: int, k: int, use_dc_split: bool) -> tuple[np.ndarray, int]:
    if use_dc_split:
        sqrt_l = float(np.sqrt(seq_len))
        if k == 1:
            (dc_mean,) = struct.unpack_from("<e", buf, offset)
            offset += 2
            coeffs = np.array([float(dc_mean) * sqrt_l], dtype=np.float32)
        else:
            dc_mean, scale = struct.unpack_from("<ee", buf, offset)
            offset += 4
            q = np.frombuffer(buf, dtype=np.int8, count=k - 1, offset=offset)
            offset += k - 1
            coeffs = np.empty(k, dtype=np.float32)
            coeffs[0] = float(dc_mean) * sqrt_l
            coeffs[1:] = q.astype(np.float32) * float(scale)
        return _inverse_spectral(coeffs, seq_len, basis_id), offset

    mean_val, scale = struct.unpack_from("<ee", buf, offset)
    offset += 4
    q = np.frombuffer(buf, dtype=np.int8, count=k, offset=offset)
    offset += k
    coeffs_c = q.astype(np.float32) * float(scale)
    return _inverse_spectral(coeffs_c, seq_len, basis_id) + float(mean_val), offset


def _pack_sparse_residual(orig: np.ndarray, recon: np.ndarray, top_r: int) -> bytes:
    """Pack top-r largest residual spikes as (scale: float16, idx: uint8[r], val: int8[r])."""
    if top_r <= 0:
        return b""
    res = orig - recon
    idx = np.argsort(np.abs(res))[-top_r:]
    idx = np.sort(idx).astype(np.uint8)
    vals = res[idx]
    max_abs = float(np.max(np.abs(vals)))
    scale = np.float16(max_abs / 127.0) if max_abs > 1e-8 else np.float16(1.0)
    q_vals = np.clip(np.rint(vals / float(scale)), -127, 127).astype(np.int8)
    return struct.pack("<e", float(scale)) + idx.tobytes() + q_vals.tobytes()


def _unpack_sparse_residual(buf: bytes, offset: int, top_r: int, seq_len: int) -> tuple[np.ndarray, int]:
    patch = np.zeros(seq_len, dtype=np.float32)
    if top_r <= 0:
        return patch, offset
    (scale,) = struct.unpack_from("<e", buf, offset)
    offset += 2
    idx = np.frombuffer(buf, dtype=np.uint8, count=top_r, offset=offset)
    offset += top_r
    q_vals = np.frombuffer(buf, dtype=np.int8, count=top_r, offset=offset)
    offset += top_r
    patch[idx] = q_vals.astype(np.float32) * float(scale)
    return patch, offset


def _pack_binary_events(x: np.ndarray) -> bytes:
    """Exact event-change encoding for Brake ({0, 1})."""
    b = (np.rint(np.clip(x, 0.0, 1.0))).astype(np.uint8)
    init = int(b[0])
    changes = np.nonzero(b[1:] != b[:-1])[0] + 1
    header = (init << 7) | (int(len(changes)) & 0x7F)
    return bytes([header]) + changes.astype(np.uint8).tobytes()


def _unpack_binary_events(buf: bytes, offset: int, seq_len: int) -> tuple[np.ndarray, int]:
    header = buf[offset]
    offset += 1
    init = (header >> 7) & 1
    count = header & 0x7F
    changes = np.frombuffer(buf, dtype=np.uint8, count=count, offset=offset)
    offset += count

    out = np.empty(seq_len, dtype=np.float32)
    cur = init
    prev = 0
    for idx in changes:
        idx_i = int(idx)
        out[prev:idx_i] = float(cur)
        cur = 1 - cur
        prev = idx_i
    out[prev:] = float(cur)
    return out, offset


def _pack_int_events(x: np.ndarray) -> bytes:
    """Exact change-point encoding for nGear (integers 0..255)."""
    g = np.clip(np.rint(x), 0, 255).astype(np.uint8)
    init = int(g[0])
    changes = np.nonzero(g[1:] != g[:-1])[0] + 1
    vals = g[changes]
    return bytes([init, int(len(changes))]) + changes.astype(np.uint8).tobytes() + vals.tobytes()


def _unpack_int_events(buf: bytes, offset: int, seq_len: int) -> tuple[np.ndarray, int]:
    init = buf[offset]
    count = buf[offset + 1]
    offset += 2
    changes = np.frombuffer(buf, dtype=np.uint8, count=count, offset=offset)
    offset += count
    vals = np.frombuffer(buf, dtype=np.uint8, count=count, offset=offset)
    offset += count

    out = np.empty(seq_len, dtype=np.float32)
    cur = init
    prev = 0
    for idx, val in zip(changes, vals):
        idx_i = int(idx)
        out[prev:idx_i] = float(cur)
        cur = int(val)
        prev = idx_i
    out[prev:] = float(cur)
    return out, offset


def _pack_throttle_rle(x: np.ndarray, q_step: int) -> bytes:
    """
    Plateau-aware change-point RLE encoding for Throttle [0, 100].
    Quantizes values to multiples of q_step (q_step=1 keeps exact integers 0..100).
    Long 0% braking zones and 100% straights collapse to 2 bytes each.
    """
    q = np.clip(np.rint(np.clip(x, 0.0, 100.0) / float(q_step)), 0, 100 // q_step + 1).astype(np.uint8)
    init = int(q[0])
    changes = np.nonzero(q[1:] != q[:-1])[0] + 1
    vals = q[changes]
    return bytes([init, int(len(changes))]) + changes.astype(np.uint8).tobytes() + vals.tobytes()


def _unpack_throttle_rle(buf: bytes, offset: int, seq_len: int, q_step: int) -> tuple[np.ndarray, int]:
    init = buf[offset]
    count = buf[offset + 1]
    offset += 2
    changes = np.frombuffer(buf, dtype=np.uint8, count=count, offset=offset)
    offset += count
    vals = np.frombuffer(buf, dtype=np.uint8, count=count, offset=offset)
    offset += count

    out = np.empty(seq_len, dtype=np.float32)
    cur = float(init * q_step)
    prev = 0
    for idx, val in zip(changes, vals):
        idx_i = int(idx)
        out[prev:idx_i] = cur
        cur = float(int(val) * q_step)
        prev = idx_i
    out[prev:] = cur
    return np.clip(out, 0.0, 100.0), offset


def encode_window(
    window: np.ndarray,
    cfg: CodecConfig,
    use_zlib: bool = False,
    gear_ratios: np.ndarray | None = None,
) -> bytes:
    """
    Encode a telemetry window of shape (seq_len, 5) into a self-describing byte payload.
    """
    cfg.validate()
    if window.shape != (cfg.seq_len, len(CHANNELS)):
        raise ValueError(f"Expected shape ({cfg.seq_len}, {len(CHANNELS)}), got {window.shape}")

    basis_id = _BASIS_NAME_TO_ID[cfg.basis]
    use_dc = basis_id == BASIS_DCT
    use_rle = cfg.throttle_mode == "rle"

    s_idx = CHANNELS.index("Speed")
    r_idx = CHANNELS.index("RPM")
    t_idx = CHANNELS.index("Throttle")
    b_idx = CHANNELS.index("Brake")
    g_idx = CHANNELS.index("nGear")

    # Header (8 bytes): seq_len (uint16), basis_id, k_s, k_r, k_t, aux (top_r or q_step), flags
    flags = 0
    if cfg.use_physics_bounds:
        flags |= FLAG_PHYSICS_BOUNDS
    if cfg.use_gear_ratio_rpm:
        flags |= FLAG_GEAR_RATIO_RPM
    if use_rle:
        flags |= FLAG_THROTTLE_RLE

    aux_byte = cfg.throttle_q_step if use_rle else cfg.throttle_top_r
    header = struct.pack("<HBBBBBB", cfg.seq_len, basis_id, cfg.k_speed, cfg.k_rpm, cfg.k_throttle, aux_byte, flags)

    p_speed = _pack_spectral_channel(window[:, s_idx], basis_id, cfg.k_speed, use_dc)

    if cfg.use_gear_ratio_rpm:
        # Encode residual against reconstructed Speed and rounded nGear so encoder/decoder stay in exact sync
        rec_s, _ = _unpack_spectral_channel(p_speed, 0, cfg.seq_len, basis_id, cfg.k_speed, use_dc)
        if cfg.use_physics_bounds:
            rec_s = np.clip(rec_s, 0.0, 400.0)
        ratios = DEFAULT_F1_GEAR_RATIOS if gear_ratios is None else gear_ratios
        rpm_base = _compute_rpm_baseline(rec_s, window[:, g_idx], ratios)
        rpm_target = window[:, r_idx].astype(np.float32) - rpm_base
    else:
        rpm_target = window[:, r_idx]

    p_rpm = _pack_spectral_channel(rpm_target, basis_id, cfg.k_rpm, use_dc)

    if use_rle:
        p_throttle = _pack_throttle_rle(window[:, t_idx], cfg.throttle_q_step)
        p_t_res = b""
    else:
        p_throttle = _pack_spectral_channel(window[:, t_idx], basis_id, cfg.k_throttle, use_dc)
        if cfg.throttle_top_r > 0:
            rec_t, _ = _unpack_spectral_channel(p_throttle, 0, cfg.seq_len, basis_id, cfg.k_throttle, use_dc)
            if cfg.use_physics_bounds:
                rec_t = np.clip(rec_t, 0.0, 100.0)
            p_t_res = _pack_sparse_residual(window[:, t_idx].astype(np.float32), rec_t, cfg.throttle_top_r)
        else:
            p_t_res = b""

    p_brake = _pack_binary_events(window[:, b_idx])
    p_gear = _pack_int_events(window[:, g_idx])

    payload = header + p_speed + p_rpm + p_throttle + p_t_res + p_brake + p_gear
    if use_zlib:
        return zlib.compress(payload, level=6)
    return payload


def decode_window(
    payload: bytes,
    compressed: bool = False,
    gear_ratios: np.ndarray | None = None,
) -> np.ndarray:
    """
    Decode a self-describing byte payload back into a (seq_len, 5) float32 window.
    """
    buf = zlib.decompress(payload) if compressed else payload
    seq_len, basis_id, k_s, k_r, k_t, aux_byte, flags = struct.unpack_from("<HBBBBBB", buf, 0)
    offset = 8
    use_dc = basis_id == BASIS_DCT
    use_bounds = bool(flags & FLAG_PHYSICS_BOUNDS)
    use_gear_ratio = bool(flags & FLAG_GEAR_RATIO_RPM)
    use_rle = bool(flags & FLAG_THROTTLE_RLE)

    speed, offset = _unpack_spectral_channel(buf, offset, seq_len, basis_id, k_s, use_dc)
    if use_bounds:
        speed = np.clip(speed, 0.0, 400.0)

    rpm_part, offset = _unpack_spectral_channel(buf, offset, seq_len, basis_id, k_r, use_dc)

    if use_rle:
        throttle, offset = _unpack_throttle_rle(buf, offset, seq_len, q_step=max(1, aux_byte))
    else:
        throttle, offset = _unpack_spectral_channel(buf, offset, seq_len, basis_id, k_t, use_dc)
        if use_bounds:
            throttle = np.clip(throttle, 0.0, 100.0)
        if aux_byte > 0:
            patch, offset = _unpack_sparse_residual(buf, offset, aux_byte, seq_len)
            throttle = throttle + patch
            if use_bounds:
                throttle = np.clip(throttle, 0.0, 100.0)
        if use_bounds:
            throttle = np.where(throttle <= 2.5, 0.0, throttle)
            throttle = np.where(throttle >= 97.5, 100.0, throttle)

    brake, offset = _unpack_binary_events(buf, offset, seq_len)
    gear, offset = _unpack_int_events(buf, offset, seq_len)

    if use_gear_ratio:
        ratios = DEFAULT_F1_GEAR_RATIOS if gear_ratios is None else gear_ratios
        rpm = _compute_rpm_baseline(speed, gear, ratios) + rpm_part
    else:
        rpm = rpm_part

    if use_bounds:
        rpm = np.clip(rpm, 0.0, 18000.0)

    out = np.empty((seq_len, len(CHANNELS)), dtype=np.float32)
    out[:, CHANNELS.index("Speed")] = speed
    out[:, CHANNELS.index("RPM")] = rpm
    out[:, CHANNELS.index("Throttle")] = throttle
    out[:, CHANNELS.index("Brake")] = brake
    out[:, CHANNELS.index("nGear")] = gear
    return out
