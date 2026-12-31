"""
Head-to-head RPM benchmark: JPEG-DCT + rANS (K=52) vs Swinging Door Trending (SDT).

Measures exact wire bytes, average vertices kept, PSNR, MAE, and Max Error (RPM)
across Silverstone SAI, Spain SAI, and Monaco LEC (684 real windows).
"""

from __future__ import annotations

import math
import struct

import numpy as np

from src.config import CHANNELS, WINDOW_SIZE
from src.ingestion import load_driver_telemetry
from src.jpeg_dct_codec import JpegCodecConfig, _pack_banded_channel, _unpack_banded_channel
from src.preprocessing import preprocess_dataset
from src.rans_jpeg_codec import RANSJpegConfig, fit_rans_tables, rans_encode, _quantize_channel_banded


def psnr(orig: np.ndarray, recon: np.ndarray) -> float:
    mse = float(np.mean((orig - recon) ** 2))
    if mse == 0.0:
        return float("inf")
    rng = float(np.max(orig) - np.min(orig)) or 1.0
    return 20.0 * math.log10(rng) - 10.0 * math.log10(mse)


def sdt_compress(x: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Swinging Door Trending (SDT) with strict chord verification:
    every discarded point between consecutive vertices is guaranteed to stay
    within +-tol of the reconstructed straight line (no 2*tol overshoot!).
    """
    n = len(x)
    idx_list = [0]
    val_list = [float(x[0])]

    a_idx = 0
    a_val = float(x[0])
    u_slope = float("inf")
    l_slope = float("-inf")

    for i in range(1, n):
        xi = float(x[i])
        dt = float(i - a_idx)
        # Candidate chord slope from anchor directly to (i, xi) must keep all
        # previous points inside +-tol (tracked by u_slope / l_slope!).
        slope_i = (xi - a_val) / dt
        if slope_i > u_slope or slope_i < l_slope:
            prev_i = i - 1
            prev_v = float(x[prev_i])
            idx_list.append(prev_i)
            val_list.append(prev_v)
            a_idx = prev_i
            a_val = prev_v
            u_slope = xi + tol - a_val
            l_slope = xi - tol - a_val
        else:
            up = (xi + tol - a_val) / dt
            lo = (xi - tol - a_val) / dt
            if up < u_slope:
                u_slope = up
            if lo > l_slope:
                l_slope = lo

    if idx_list[-1] != n - 1:
        idx_list.append(n - 1)
        val_list.append(float(x[-1]))

    return np.asarray(idx_list, dtype=np.uint8), np.asarray(val_list, dtype=np.float32)


def pack_sdt_rpm(x: np.ndarray, tol: float) -> tuple[bytes, np.ndarray, int]:
    """
    Serialize SDT vertices using exact uint8 interior indices + per-window
    min/scale float16 + uint8 vertex values:
      [count: u8] [min: f16] [scale: f16] [interior_idx: u8*(count-2)] [q_vals: u8*count]
    Returns (wire_bytes, reconstructed_curve, num_vertices).
    """
    v_idx, v_val = sdt_compress(x.astype(np.float32), tol)
    count = len(v_idx)

    v_min = float(np.float16(np.min(v_val)))
    v_span = float(np.max(v_val)) - v_min
    scale = float(np.float16(v_span / 255.0)) if v_span > 1e-6 else 1.0
    if scale == 0.0:
        scale = 1.0

    q_vals = np.clip(np.rint((v_val - v_min) / scale), 0, 255).astype(np.uint8)
    interior = v_idx[1:-1].tobytes()
    payload = struct.pack("<Bee", count, v_min, scale) + interior + q_vals.tobytes()

    # Decode to verify exact round-trip reconstruction
    d_count, d_min, d_scale = struct.unpack_from("<Bee", payload, 0)
    off = 5
    d_interior = np.frombuffer(payload, dtype=np.uint8, count=max(0, d_count - 2), offset=off)
    off += max(0, d_count - 2)
    d_q = np.frombuffer(payload, dtype=np.uint8, count=d_count, offset=off)

    full_idx = np.concatenate(([0], d_interior, [len(x) - 1])).astype(np.float32)
    full_val = d_q.astype(np.float32) * float(d_scale) + float(d_min)
    recon = np.interp(np.arange(len(x), dtype=np.float32), full_idx, full_val).astype(np.float32)
    return payload, recon, count


def eval_track(label: str, windows: list[np.ndarray], tables, j_cfg: JpegCodecConfig) -> None:
    r_i = CHANNELS.index("RPM")

    # Baseline JPEG-DCT (RPM only) + exact rANS bytes for RPM alone
    b_jpeg_sizes, b_rans_sizes, b_psnrs, b_maes, b_maxs = [], [], [], [], []
    for w in windows:
        rpm = w[:, r_i].astype(np.float32)
        p_j = _pack_banded_channel(rpm, j_cfg.k_rpm, j_cfg.bands_rpm)
        rec, _ = _unpack_banded_channel(p_j, 0, WINDOW_SIZE, j_cfg.k_rpm, j_cfg.bands_rpm)
        rec = np.clip(rec, 0.0, 18000.0)
        b_jpeg_sizes.append(len(p_j))

        dc, sc, syms = _quantize_channel_banded(rpm, j_cfg.k_rpm, j_cfg.bands_rpm)
        rans_b = rans_encode([(s, tables[nb]) for (s, nb) in syms])
        # Exact RPM wire bytes when bundled with shared header (dc + n_sc + scales + rANS bytes)
        b_rans_sizes.append(3 + 2 * len(sc) + len(rans_b))

        err = np.abs(rpm - rec)
        b_psnrs.append(psnr(rpm, rec))
        b_maes.append(float(np.mean(err)))
        b_maxs.append(float(np.max(err)))

    print("=" * 94)
    print(f"RPM: JPEG-DCT + rANS (K=52) vs SDT — {label} ({len(windows)} windows)")
    print("=" * 94)
    print(f"{'Method':<24} | {'RPM B':>6} | {'Verts':>5} | {'PSNR':>7} | {'MAE':>6} | {'MaxErr':>7}")
    print("-" * 94)
    print(
        f"{'JPEG-DCT K=52 (fixed)':<24} | {np.mean(b_jpeg_sizes):6.1f} | {'  -  ':>5} | "
        f"{np.mean(b_psnrs):7.2f} | {np.mean(b_maes):6.1f} | {np.mean(b_maxs):7.1f}"
    )
    print(
        f"{'JPEG-DCT K=52 + rANS':<24} | {np.mean(b_rans_sizes):6.1f} | {'  -  ':>5} | "
        f"{np.mean(b_psnrs):7.2f} | {np.mean(b_maes):6.1f} | {np.mean(b_maxs):7.1f}"
    )

    for tol in [50.0, 75.0, 100.0, 150.0, 200.0, 250.0]:
        sizes, verts, ps, maes, maxs = [], [], [], [], []
        for w in windows:
            rpm = w[:, r_i].astype(np.float32)
            payload, rec, nv = pack_sdt_rpm(rpm, tol)
            err = np.abs(rpm - rec)
            sizes.append(len(payload))
            verts.append(nv)
            ps.append(psnr(rpm, rec))
            maes.append(float(np.mean(err)))
            maxs.append(float(np.max(err)))
        print(
            f"{f'SDT tol={int(tol):3d} RPM':<24} | {np.mean(sizes):6.1f} | {np.mean(verts):5.1f} | "
            f"{np.mean(ps):7.2f} | {np.mean(maes):6.1f} | {np.mean(maxs):7.1f}"
        )
    print("=" * 94 + "\n")


def main() -> None:
    j_cfg = JpegCodecConfig(k_speed=16, k_rpm=52, k_throttle=32, throttle_top_r=8)
    r_cfg = RANSJpegConfig(k_speed=16, k_rpm=52, k_throttle=32, throttle_top_r=8)

    train_ws = []
    for gp in ("Silverstone", "Monza"):
        ds = load_driver_telemetry(2024, gp, "R", "LEC", min_samples=20)
        train_ws.extend(w for p in preprocess_dataset(ds) for w in p["windows"])
    tables = fit_rans_tables(train_ws, r_cfg)

    for label, gp, drv in [
        ("Silverstone 2024 - SAI", "Silverstone", "SAI"),
        ("Spain 2024 - SAI", "Spain", "SAI"),
        ("Monaco 2024 - LEC", "Monaco", "LEC"),
    ]:
        ds = load_driver_telemetry(2024, gp, "R", drv, min_samples=20)
        ws = [w for p in preprocess_dataset(ds) for w in p["windows"]]
        eval_track(label, ws, tables, j_cfg)


if __name__ == "__main__":
    main()
