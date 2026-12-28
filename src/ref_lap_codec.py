"""
2. Reference-Lap Differential Coding (Aligned by Track Distance).

The classic motorsport compression trick: both car and pit wall store a single
reference lap indexed by TRACK DISTANCE (not time), so every braking zone and
apex lines up across laps even when lap times drift by seconds.

For each new lap:
  - Compute residual = current_lap - reference_lap.
  - Because most of the lap repeats identically, continuous residuals pack into
    a tiny handful of DCT modes, and discrete residuals (Brake / nGear diffs)
    are mostly zero and collapse to just a few bytes of change-point events!
  - If a lap deviates heavily (Safety Car, pit stop, spin, rain), the encoder
    automatically falls back to encoding the full lap directly (flag bit = 0).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import interp1d

from src.config import CHANNELS
from src.spectral_codec import (
    _pack_spectral_channel,
    _unpack_spectral_channel,
    BASIS_DCT,
)


@dataclass
class RefLapConfig:
    grid_points: int = 512  # ~11.5m spacing on a 5.9 km lap (multiple of 128)
    k_speed: int = 24       # for FULL-lap residual (512 points! ~4.7% of modes)
    k_rpm: int = 40         # ~7.8% of modes
    k_throttle: int = 36    # ~7.0% of modes
    throttle_top_r: int = 0  # sparse spike patches for shifted braking points (uint16 indices)
    fallback_k_speed: int = 64
    fallback_k_rpm: int = 160
    fallback_k_throttle: int = 128
    max_speed_mae_for_delta: float = 25.0  # km/h; triggers fallback on SC/pit/spin


def resample_lap_by_distance(lap_df, grid_points: int = 512, track_length: float | None = None) -> tuple[np.ndarray, float]:
    """
    Resample a FastF1 lap DataFrame onto a uniform track-distance grid.
    Uses FastF1's 'Distance' column if present; otherwise integrates Speed over Time.

    Returns (array of shape (grid_points, 5), lap_distance_meters).
    """
    t = lap_df["Time"].dt.total_seconds().to_numpy(dtype=np.float64)
    if "Distance" in lap_df.columns:
        dist = lap_df["Distance"].to_numpy(dtype=np.float64)
    else:
        speed_ms = lap_df["Speed"].to_numpy(dtype=np.float64) / 3.6
        dt = np.diff(t, prepend=t[0])
        dist = np.cumsum(speed_ms * np.maximum(dt, 0.0))

    # Ensure strictly increasing distance for interp1d
    keep = np.concatenate(([True], np.diff(dist) > 1e-6))
    dist = dist[keep]
    total_len = float(track_length) if track_length is not None else float(dist[-1])
    grid = np.linspace(dist[0], total_len, grid_points)

    out = np.empty((grid_points, len(CHANNELS)), dtype=np.float32)
    for i, ch in enumerate(CHANNELS):
        vals = lap_df[ch].to_numpy(dtype=np.float64)[keep]
        kind = "nearest" if ch in ("Brake", "nGear") else "linear"
        f = interp1d(dist, vals, kind=kind, bounds_error=False, fill_value=(vals[0], vals[-1]))
        out[:, i] = f(grid).astype(np.float32)
    return out, total_len


def build_reference_lap(laps: list[np.ndarray]) -> np.ndarray:
    """Build a robust median reference lap (ignores single-lap overtakes/glitches)."""
    stack = np.stack(laps, axis=0)  # (num_laps, grid_points, 5)
    ref = np.median(stack, axis=0).astype(np.float32)
    ref[:, CHANNELS.index("Brake")] = np.rint(np.clip(ref[:, CHANNELS.index("Brake")], 0.0, 1.0))
    ref[:, CHANNELS.index("nGear")] = np.rint(np.clip(ref[:, CHANNELS.index("nGear")], 0.0, 8.0))
    return ref


def _pack_binary_events_u16(x: np.ndarray) -> bytes:
    """Lossless binary change-point events with uint16 indices (supports laps > 255 points)."""
    b = np.rint(np.clip(x, 0.0, 1.0)).astype(np.uint8)
    init = int(b[0])
    changes = np.nonzero(b[1:] != b[:-1])[0] + 1
    return struct.pack("<BH", init, len(changes)) + changes.astype(np.uint16).tobytes()


def _unpack_binary_events_u16(buf: bytes, offset: int, seq_len: int) -> tuple[np.ndarray, int]:
    init, count = struct.unpack_from("<BH", buf, offset)
    offset += 3
    changes = np.frombuffer(buf, dtype=np.uint16, count=count, offset=offset)
    offset += 2 * count

    out = np.empty(seq_len, dtype=np.float32)
    cur = int(init)
    prev = 0
    for idx in changes:
        idx_i = int(idx)
        out[prev:idx_i] = float(cur)
        cur = 1 - cur
        prev = idx_i
    out[prev:] = float(cur)
    return out, offset


def _pack_int_events_u16(x: np.ndarray) -> bytes:
    """Lossless integer change-point events with uint16 indices (supports laps > 255 points)."""
    g = np.clip(np.rint(x), 0, 255).astype(np.uint8)
    init = int(g[0])
    changes = np.nonzero(g[1:] != g[:-1])[0] + 1
    vals = g[changes]
    return struct.pack("<BH", init, len(changes)) + changes.astype(np.uint16).tobytes() + vals.tobytes()


def _unpack_int_events_u16(buf: bytes, offset: int, seq_len: int) -> tuple[np.ndarray, int]:
    init, count = struct.unpack_from("<BH", buf, offset)
    offset += 3
    changes = np.frombuffer(buf, dtype=np.uint16, count=count, offset=offset)
    offset += 2 * count
    vals = np.frombuffer(buf, dtype=np.uint8, count=count, offset=offset)
    offset += count

    out = np.empty(seq_len, dtype=np.float32)
    cur = int(init)
    prev = 0
    for idx, val in zip(changes, vals):
        idx_i = int(idx)
        out[prev:idx_i] = float(cur)
        cur = int(val)
        prev = idx_i
    out[prev:] = float(cur)
    return out, offset


def _pack_signed_events(diff: np.ndarray, offset_bias: int = 12) -> bytes:
    """
    Exact change-point encoding for small signed integer diffs (e.g. nGear - ref_nGear).
    Adds offset_bias so negative diffs fit in uint8 [0..255].
    """
    d = np.clip(np.rint(diff) + offset_bias, 0, 255).astype(np.uint8)
    init = int(d[0])
    changes = np.nonzero(d[1:] != d[:-1])[0] + 1
    vals = d[changes]
    # Note: count can exceed 255 only on chaotic laps; store as uint16 for safety
    return struct.pack("<BH", init, len(changes)) + changes.astype(np.uint16).tobytes() + vals.tobytes()


def _unpack_signed_events(buf: bytes, offset: int, seq_len: int, offset_bias: int = 12) -> tuple[np.ndarray, int]:
    init, count = struct.unpack_from("<BH", buf, offset)
    offset += 3
    changes = np.frombuffer(buf, dtype=np.uint16, count=count, offset=offset)
    offset += 2 * count
    vals = np.frombuffer(buf, dtype=np.uint8, count=count, offset=offset)
    offset += count

    out = np.empty(seq_len, dtype=np.float32)
    cur = float(int(init) - offset_bias)
    prev = 0
    for idx, val in zip(changes, vals):
        idx_i = int(idx)
        out[prev:idx_i] = cur
        cur = float(int(val) - offset_bias)
        prev = idx_i
    out[prev:] = cur
    return out, offset


def _pack_sparse_residual_u16(orig: np.ndarray, recon: np.ndarray, top_r: int) -> bytes:
    """Pack top-r largest residual spikes with uint16 indices (supports full 512-pt laps)."""
    if top_r <= 0:
        return b""
    res = orig - recon
    idx = np.argsort(np.abs(res))[-top_r:]
    idx = np.sort(idx).astype(np.uint16)
    vals = res[idx]
    max_abs = float(np.max(np.abs(vals)))
    scale = float(np.float16(max_abs / 127.0)) if max_abs > 1e-8 else 1.0
    if scale == 0.0:
        scale = 1.0
    q_vals = np.clip(np.rint(vals / scale), -127, 127).astype(np.int8)
    return struct.pack("<e", scale) + idx.tobytes() + q_vals.tobytes()


def _unpack_sparse_residual_u16(buf: bytes, offset: int, top_r: int, seq_len: int) -> tuple[np.ndarray, int]:
    patch = np.zeros(seq_len, dtype=np.float32)
    if top_r <= 0:
        return patch, offset
    (scale,) = struct.unpack_from("<e", buf, offset)
    offset += 2
    idx = np.frombuffer(buf, dtype=np.uint16, count=top_r, offset=offset)
    offset += 2 * top_r
    q_vals = np.frombuffer(buf, dtype=np.int8, count=top_r, offset=offset)
    offset += top_r
    patch[idx] = q_vals.astype(np.float32) * float(scale)
    return patch, offset


def encode_lap_delta(lap: np.ndarray, ref_lap: np.ndarray, cfg: RefLapConfig | None = None) -> tuple[bytes, bool]:
    """
    Encode a distance-aligned lap (grid_points, 5) relative to ref_lap.
    Returns (payload_bytes, used_delta_flag).
    """
    cfg = cfg or RefLapConfig()
    n = lap.shape[0]
    s_i = CHANNELS.index("Speed")
    r_i = CHANNELS.index("RPM")
    t_i = CHANNELS.index("Throttle")
    b_i = CHANNELS.index("Brake")
    g_i = CHANNELS.index("nGear")

    speed_mae = float(np.mean(np.abs(lap[:, s_i] - ref_lap[:, s_i])))
    use_delta = speed_mae <= cfg.max_speed_mae_for_delta

    if use_delta:
        ks, kr, kt = cfg.k_speed, cfg.k_rpm, cfg.k_throttle
        top_r = cfg.throttle_top_r
        s_vec = lap[:, s_i] - ref_lap[:, s_i]
        r_vec = lap[:, r_i] - ref_lap[:, r_i]
        t_vec = lap[:, t_i] - ref_lap[:, t_i]
        # Brake diff: XOR (1 where lap differs from ref) -> almost all zeros!
        b_diff = (np.rint(lap[:, b_i]) != np.rint(ref_lap[:, b_i])).astype(np.float32)
        g_diff = np.rint(lap[:, g_i]) - np.rint(ref_lap[:, g_i])
    else:
        ks, kr, kt = cfg.fallback_k_speed, cfg.fallback_k_rpm, cfg.fallback_k_throttle
        top_r = 0
        s_vec, r_vec, t_vec = lap[:, s_i], lap[:, r_i], lap[:, t_i]
        b_diff, g_diff = lap[:, b_i], lap[:, g_i]

    # Header (10 bytes): grid_points (u16), ks (u16), kr (u16), kt (u16), top_r (u8), flags (u8)
    flags = 1 if use_delta else 0
    header = struct.pack("<HHHHBB", n, ks, kr, kt, top_r, flags)

    p_s = _pack_spectral_channel(s_vec, BASIS_DCT, ks, use_dc_split=True)
    p_r = _pack_spectral_channel(r_vec, BASIS_DCT, kr, use_dc_split=True)
    p_t = _pack_spectral_channel(t_vec, BASIS_DCT, kt, use_dc_split=True)
    if top_r > 0:
        t_rec, _ = _unpack_spectral_channel(p_t, 0, n, BASIS_DCT, kt, use_dc_split=True)
        t_full_rec = np.clip(ref_lap[:, t_i] + t_rec, 0.0, 100.0)
        p_t_res = _pack_sparse_residual_u16(lap[:, t_i].astype(np.float32), t_full_rec, top_r)
    else:
        p_t_res = b""
    p_b = _pack_binary_events_u16(b_diff)
    p_g = _pack_signed_events(g_diff) if use_delta else _pack_int_events_u16(g_diff)
    return header + p_s + p_r + p_t + p_t_res + p_b + p_g, use_delta


def decode_lap_delta(payload: bytes, ref_lap: np.ndarray) -> np.ndarray:
    """Decode a payload produced by encode_lap_delta using the shared ref_lap."""
    n, ks, kr, kt, top_r, flags = struct.unpack_from("<HHHHBB", payload, 0)
    offset = 10
    use_delta = bool(flags & 1)

    s_part, offset = _unpack_spectral_channel(payload, offset, n, BASIS_DCT, ks, use_dc_split=True)
    r_part, offset = _unpack_spectral_channel(payload, offset, n, BASIS_DCT, kr, use_dc_split=True)
    t_part, offset = _unpack_spectral_channel(payload, offset, n, BASIS_DCT, kt, use_dc_split=True)
    if top_r > 0:
        t_patch, offset = _unpack_sparse_residual_u16(payload, offset, top_r, n)
    else:
        t_patch = None
    b_part, offset = _unpack_binary_events_u16(payload, offset, n)
    if use_delta:
        g_part, offset = _unpack_signed_events(payload, offset, n)
    else:
        g_part, offset = _unpack_int_events_u16(payload, offset, n)

    s_i = CHANNELS.index("Speed")
    r_i = CHANNELS.index("RPM")
    t_i = CHANNELS.index("Throttle")
    b_i = CHANNELS.index("Brake")
    g_i = CHANNELS.index("nGear")

    out = np.empty((n, len(CHANNELS)), dtype=np.float32)
    if use_delta:
        out[:, s_i] = np.clip(ref_lap[:, s_i] + s_part, 0.0, 400.0)
        out[:, r_i] = np.clip(ref_lap[:, r_i] + r_part, 0.0, 18000.0)
        t_rec = np.clip(ref_lap[:, t_i] + t_part, 0.0, 100.0)
        if t_patch is not None:
            t_rec = np.clip(t_rec + t_patch, 0.0, 100.0)
        out[:, t_i] = t_rec
        out[:, b_i] = (np.rint(ref_lap[:, b_i]).astype(np.int32) ^ np.rint(b_part).astype(np.int32)).astype(np.float32)
        out[:, g_i] = np.clip(np.rint(ref_lap[:, g_i] + g_part), 0.0, 8.0)
    else:
        out[:, s_i] = np.clip(s_part, 0.0, 400.0)
        out[:, r_i] = np.clip(r_part, 0.0, 18000.0)
        out[:, t_i] = np.clip(t_part, 0.0, 100.0)
        out[:, b_i] = np.rint(np.clip(b_part, 0.0, 1.0))
        out[:, g_i] = np.clip(np.rint(g_part), 0.0, 8.0)
    return out
