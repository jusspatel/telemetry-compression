"""
Side-by-side anti-ringing benchmark for Throttle (zero modifications to existing codecs).

Tests fixes in cheapest-to-strongest order against current JPEG-DCT + rANS (16,52,32)+r8:
  0. Baseline:      JPEG-DCT (16,52,32)+r8 + rail-snap [<=2.5 -> 0, >=97.5 -> 100]
  1. Lanczos:       Spectral sigma tapering (0 B extra, decoder-only)
  2. EA-Median:     Edge-aware 3-tap median filter (0 B extra, decoder-only)
  3. Lanczos+Med:   Both zero-byte filters stacked
  4. 3-State+DCT12: Exact 0%/partial/100% event mask + DCT ONLY on partial samples (no +r8!)
  5. 3-State+DCT16: Same, with K=16 on partial samples
"""

from __future__ import annotations

import math
import struct

import numpy as np
from scipy.fft import dct, idct

from src.config import CHANNELS, WINDOW_SIZE
from src.ingestion import load_driver_telemetry
from src.jpeg_dct_codec import JpegCodecConfig, _pack_banded_channel, _slice_bands, _unpack_banded_channel
from src.preprocessing import preprocess_dataset
from src.rans_jpeg_codec import (
    RANSJpegConfig,
    encode_rans_jpeg_window,
    fit_rans_tables,
)
from src.spectral_codec import _pack_sparse_residual, _unpack_sparse_residual


def psnr(orig: np.ndarray, recon: np.ndarray) -> float:
    mse = float(np.mean((orig - recon) ** 2))
    if mse == 0.0:
        return float("inf")
    rng = float(np.max(orig) - np.min(orig)) or 1.0
    return 20.0 * math.log10(rng) - 10.0 * math.log10(mse)


def rail_snap(x: np.ndarray) -> np.ndarray:
    y = np.clip(x, 0.0, 100.0)
    y = np.where(y <= 2.5, 0.0, y)
    y = np.where(y >= 97.5, 100.0, y)
    return y


def _unpack_throttle_dct_coeffs(buf: bytes, seq_len: int, k: int, bands) -> np.ndarray:
    """Reconstruct raw DCT coefficient array (length seq_len) from _pack_banded_channel output."""
    (chunk_len,) = struct.unpack_from("<H", buf, 0)
    chunk = buf[2 : 2 + chunk_len]
    dc_mean, n_scales = struct.unpack_from("<eB", chunk, 0)
    scales = struct.unpack_from(f"<{n_scales}e", chunk, 3)

    from src.jpeg_dct_codec import _BitReader
    br = _BitReader(chunk[3 + 2 * n_scales :])
    coeffs = np.zeros(seq_len, dtype=np.float32)
    coeffs[0] = float(dc_mean) * float(np.sqrt(seq_len))
    for (start, end_excl, nbits), scale in zip(_slice_bands(k, bands), scales):
        q_max = (1 << (nbits - 1)) - 1
        for idx in range(start, end_excl):
            coeffs[idx] = float(br.read(nbits) - q_max) * float(scale)
    return coeffs


def apply_lanczos(coeffs: np.ndarray, k: int) -> np.ndarray:
    """Lanczos sigma factor: sin(pi*m/k)/(pi*m/k) for AC modes 1..k-1."""
    out = coeffs.copy()
    m = np.arange(1, k, dtype=np.float32)
    sigma = np.sin(np.pi * m / float(k)) / (np.pi * m / float(k))
    out[1:k] *= sigma
    return out


def edge_aware_median(x: np.ndarray, diff_thresh: float = 12.0, dev_thresh: float = 10.0) -> np.ndarray:
    """
    Smooth only small isolated ripples on flat regions:
    replace y[t] with median(y[t-1], y[t], y[t+1]) only when neighbors are close
    AND y[t] only deviates modestly from that median (preserves real pedal cliffs!).
    """
    y = x.copy()
    for t in range(1, len(x) - 1):
        a, b, c = x[t - 1], x[t], x[t + 1]
        if abs(c - a) < diff_thresh:
            med = float(np.median([a, b, c]))
            if abs(b - med) < dev_thresh:
                y[t] = med
    return y


def pack_throttle_3state_partial(thr: np.ndarray, k_partial: int) -> tuple[bytes, np.ndarray]:
    """
    Encode Throttle as:
      1. Exact 3-state change-point mask: 0 = ==0%, 1 = partial (0<x<100), 2 = ==100%
         (states packed 4 per byte as 2-bit codes)
      2. Compact DCT-II (int8) ONLY over the concatenated partial samples!
         If there are 0 partial samples, sends 0 DCT bytes.
    Returns (wire_bytes, reconstructed_throttle).
    """
    t = np.clip(thr.astype(np.float32), 0.0, 100.0)
    # Classify: 0 if ==0, 2 if ==100, else 1 (partial)
    states = np.ones(len(t), dtype=np.uint8)
    states[t <= 0.5] = 0
    states[t >= 99.5] = 2

    # Run-length / change-point mask
    init = int(states[0])
    chg_idx = np.nonzero(states[1:] != states[:-1])[0] + 1
    chg_val = states[chg_idx]

    # Pack 2-bit state codes tightly (4 states per byte)
    n_chg = len(chg_idx)
    packed_vals = bytearray((n_chg + 3) // 4)
    for i, v in enumerate(chg_val):
        packed_vals[i // 4] |= (int(v) & 0x03) << (2 * (i % 4))

    mask_bytes = bytes([init, n_chg]) + chg_idx.astype(np.uint8).tobytes() + bytes(packed_vals)

    # Extract partial samples only
    partial_pos = np.nonzero(states == 1)[0]
    n_p = len(partial_pos)
    if n_p == 0:
        dct_bytes = b""
        p_rec = np.empty(0, dtype=np.float32)
    else:
        p_vals = t[partial_pos]
        k_eff = min(k_partial, n_p)
        if n_p == 1:
            dct_bytes = struct.pack("<e", float(np.float16(p_vals[0])))
            p_rec = np.array([float(np.float16(p_vals[0]))], dtype=np.float32)
        else:
            coeffs = dct(p_vals, type=2, norm="ortho")[:k_eff]
            dc_mean = float(np.float16(coeffs[0] / np.sqrt(n_p)))
            ac = coeffs[1:]
            if ac.size == 0:
                dct_bytes = struct.pack("<e", dc_mean)
                q = np.empty(0, dtype=np.int8)
                scale = 1.0
            else:
                max_abs = float(np.max(np.abs(ac)))
                scale = float(np.float16(max_abs / 127.0)) if max_abs > 1e-8 else 1.0
                if scale == 0.0:
                    scale = 1.0
                q = np.clip(np.rint(ac / scale), -127, 127).astype(np.int8)
                dct_bytes = struct.pack("<ee", dc_mean, scale) + q.tobytes()

            full_c = np.zeros(n_p, dtype=np.float32)
            full_c[0] = dc_mean * float(np.sqrt(n_p))
            if q.size > 0:
                full_c[1:k_eff] = q.astype(np.float32) * scale
            p_rec = np.clip(idct(full_c, type=2, norm="ortho"), 0.0, 100.0).astype(np.float32)

    # Replay reconstruction
    rec = np.empty(len(t), dtype=np.float32)
    rec[states == 0] = 0.0
    rec[states == 2] = 100.0
    if n_p > 0:
        rec[partial_pos] = p_rec

    return mask_bytes + dct_bytes, rec


def pack_throttle_3state_bits(thr: np.ndarray, nbits: int) -> tuple[bytes, np.ndarray]:
    """
    Exact 3-state mask (0=0%, 1=partial, 2=100%) + direct nbits packing of partial samples.
    Zero cosine waves -> zero Gibbs ringing on flat lines AND ramps, hard error bound!
    """
    from src.jpeg_dct_codec import _BitWriter

    t = np.clip(thr.astype(np.float32), 0.0, 100.0)
    states = np.ones(len(t), dtype=np.uint8)
    states[t <= 0.5] = 0
    states[t >= 99.5] = 2

    init = int(states[0])
    chg_idx = np.nonzero(states[1:] != states[:-1])[0] + 1
    chg_val = states[chg_idx]
    n_chg = len(chg_idx)
    packed_vals = bytearray((n_chg + 3) // 4)
    for i, v in enumerate(chg_val):
        packed_vals[i // 4] |= (int(v) & 0x03) << (2 * (i % 4))
    mask_bytes = bytes([init, n_chg]) + chg_idx.astype(np.uint8).tobytes() + bytes(packed_vals)

    partial_pos = np.nonzero(states == 1)[0]
    n_p = len(partial_pos)
    levels = (1 << nbits) - 1
    if n_p == 0:
        raw_bytes = b""
        p_rec = np.empty(0, dtype=np.float32)
    else:
        q = np.clip(np.rint(t[partial_pos] / 100.0 * levels), 0, levels).astype(np.int32)
        bw = _BitWriter()
        for val in q:
            bw.write(int(val), nbits)
        raw_bytes = bw.finish()
        p_rec = q.astype(np.float32) * (100.0 / levels)

    rec = np.empty(len(t), dtype=np.float32)
    rec[states == 0] = 0.0
    rec[states == 2] = 100.0
    if n_p > 0:
        rec[partial_pos] = p_rec
    return mask_bytes + raw_bytes, rec


def run_benchmark(label: str, windows: list[np.ndarray], j_cfg: JpegCodecConfig) -> None:
    t_i = CHANNELS.index("Throttle")

    methods = [
        "0. Baseline (JPEG-DCT+r8)",
        "1. + Edge-Aware Med (0 B)",
        "2. 3-State + partial DCT24",
        "3. 3-State + partial DCT32",
        "4. 3-State + 5-bit partial",
        "5. 3-State + 6-bit partial",
    ]
    stats = {
        m: {"bytes": [], "psnr": [], "mae": [], "flat_mae": [], "flat_max": [], "ramp_mae": []}
        for m in methods
    }

    for w in windows:
        thr = w[:, t_i].astype(np.float32)
        flat_mask = (thr <= 0.5) | (thr >= 99.5)
        ramp_mask = ~flat_mask

        # Encode baseline Throttle JPEG-DCT + r8
        p_t = _pack_banded_channel(thr, j_cfg.k_throttle, j_cfg.bands_throttle)
        rec_no_r, _ = _unpack_banded_channel(p_t, 0, WINDOW_SIZE, j_cfg.k_throttle, j_cfg.bands_throttle)
        p_r8 = _pack_sparse_residual(thr, np.clip(rec_no_r, 0.0, 100.0), j_cfg.throttle_top_r)
        patch, _ = _unpack_sparse_residual(p_r8, 0, j_cfg.throttle_top_r, WINDOW_SIZE)
        base_thr_b = len(p_t) + len(p_r8)

        b24, r24 = pack_throttle_3state_partial(thr, k_partial=24)
        b32, r32 = pack_throttle_3state_partial(thr, k_partial=32)
        b5, r5 = pack_throttle_3state_bits(thr, 5)
        b6, r6 = pack_throttle_3state_bits(thr, 6)
        base_r = np.clip(rec_no_r, 0.0, 100.0) + patch
        recs = {
            "0. Baseline (JPEG-DCT+r8)": (base_thr_b, rail_snap(base_r)),
            "1. + Edge-Aware Med (0 B)": (base_thr_b, rail_snap(edge_aware_median(base_r))),
            "2. 3-State + partial DCT24": (len(b24), r24),
            "3. 3-State + partial DCT32": (len(b32), r32),
            "4. 3-State + 5-bit partial": (len(b5), r5),
            "5. 3-State + 6-bit partial": (len(b6), r6),
        }

        for m, (nbytes, rec) in recs.items():
            s = stats[m]
            s["bytes"].append(nbytes)
            s["psnr"].append(psnr(thr, rec))
            err = np.abs(thr - rec)
            s["mae"].append(float(np.mean(err)))
            if np.any(flat_mask):
                s["flat_mae"].append(float(np.mean(err[flat_mask])))
                s["flat_max"].append(float(np.max(err[flat_mask])))
            if np.any(ramp_mask):
                s["ramp_mae"].append(float(np.mean(err[ramp_mask])))

    print("=" * 102)
    print(f"THROTTLE ANTI-RINGING BENCHMARK — {label} ({len(windows)} windows)")
    print("=" * 102)
    print(f"{'Method':<27} | {'Thr B':>6} | {'PSNR':>7} | {'MAE':>6} | {'FlatMAE':>7} | {'FlatMax':>7} | {'RampMAE':>7}")
    print("-" * 102)
    for m in methods:
        s = stats[m]
        fin = [v for v in s["psnr"] if v != float("inf")]
        p_avg = float(np.mean(fin)) if fin else float("inf")
        p_str = "    inf" if p_avg == float("inf") else f"{p_avg:7.2f}"
        f_mae = float(np.mean(s["flat_mae"])) if s["flat_mae"] else 0.0
        f_max = float(np.mean(s["flat_max"])) if s["flat_max"] else 0.0
        r_mae = float(np.mean(s["ramp_mae"])) if s["ramp_mae"] else 0.0
        print(
            f"{m:<27} | {np.mean(s['bytes']):6.1f} | {p_str} | {np.mean(s['mae']):6.2f} | "
            f"{f_mae:7.3f} | {f_max:7.2f} | {r_mae:7.2f}"
        )
    print("=" * 102 + "\n")


def main() -> None:
    j_cfg = JpegCodecConfig(k_speed=16, k_rpm=52, k_throttle=32, throttle_top_r=8)
    for label, gp, drv in [
        ("Silverstone 2024 - SAI", "Silverstone", "SAI"),
        ("Spain 2024 - SAI", "Spain", "SAI"),
        ("Monaco 2024 - LEC", "Monaco", "LEC"),
    ]:
        try:
            ds = load_driver_telemetry(2024, gp, "R", drv, min_samples=20)
            ws = [w for p in preprocess_dataset(ds) for w in p["windows"]]
            if ws:
                run_benchmark(label, ws, j_cfg)
        except Exception as e:
            print(f"Skipped {label}: {e}")


if __name__ == "__main__":
    main()
