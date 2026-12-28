"""
Benchmark the 3 advanced compression codecs side-by-side against the current
DCT-II + Sparse Events winner (src/spectral_codec.py):

  1. JPEG-Style Per-Frequency Bit-Packing  (src/jpeg_dct_codec.py)
  2. Reference-Lap Differential Coding     (src/ref_lap_codec.py)
  3. RVQ Maneuver Codebook (EnCodec-style) (src/rvq_codec.py)

Zero data leakage for RVQ: codebooks are fit on LEC laps and tested on SAI.
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np

from src.config import CHANNELS, WINDOW_SIZE
from src.ingestion import load_driver_telemetry
from src.jpeg_dct_codec import JpegCodecConfig, decode_jpeg_window, encode_jpeg_window
from src.preprocessing import preprocess_dataset
from src.ref_lap_codec import (
    RefLapConfig,
    build_reference_lap,
    decode_lap_delta,
    encode_lap_delta,
    resample_lap_by_distance,
)
from src.rvq_codec import RVQCodec
from src.spectral_codec import CodecConfig, decode_window, encode_window


def psnr(orig: np.ndarray, recon: np.ndarray) -> float:
    mse = float(np.mean((orig - recon) ** 2))
    if mse == 0.0:
        return float("inf")
    rng = float(np.max(orig) - np.min(orig)) or 1.0
    return 20.0 * math.log10(rng) - 10.0 * math.log10(mse)


def fmt(v: float) -> str:
    return "   inf" if v == float("inf") else f"{v:6.2f}"


def print_row(name: str, avg_b: float, orig_b: int, psnrs: dict[str, list[float]], enc_ms: float) -> None:
    def avg_p(ch: str) -> float:
        fin = [x for x in psnrs[ch] if x != float("inf")]
        return float(np.mean(fin)) if fin else float("inf")

    cr32 = orig_b / avg_b
    cri8 = (orig_b / 4.0) / avg_b
    print(
        f"{name:<28} | {avg_b:6.1f} | {cr32:5.1f}x | {cri8:4.1f}x | "
        f"{fmt(avg_p('Speed'))} | {fmt(avg_p('RPM'))} | {fmt(avg_p('Throttle'))} | "
        f"{fmt(avg_p('Brake'))} | {fmt(avg_p('nGear'))} | {enc_ms:6.3f}"
    )


def eval_window_fn(name: str, windows: list[np.ndarray], enc_fn, dec_fn) -> None:
    sizes, times = [], []
    ps = {ch: [] for ch in CHANNELS}
    for w in windows:
        w32 = w.astype(np.float32)
        t0 = time.perf_counter()
        payload = enc_fn(w32)
        times.append((time.perf_counter() - t0) * 1000.0)
        recon = dec_fn(payload)
        sizes.append(len(payload))
        for i, ch in enumerate(CHANNELS):
            ps[ch].append(psnr(w32[:, i], recon[:, i]))
    orig_b = WINDOW_SIZE * len(CHANNELS) * 4
    print_row(name, float(np.mean(sizes)), orig_b, ps, float(np.mean(times)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark JPEG-DCT, Ref-Lap Delta, and RVQ codecs")
    parser.add_argument("--gp", type=str, default="Silverstone")
    parser.add_argument("--train-driver", type=str, default="LEC")
    parser.add_argument("--test-driver", type=str, default="SAI")
    args = parser.parse_args()

    train_ds = load_driver_telemetry(2024, args.gp, "R", args.train_driver, min_samples=20)
    test_ds = load_driver_telemetry(2024, args.gp, "R", args.test_driver, min_samples=20)

    train_windows = [w for p in preprocess_dataset(train_ds) for w in p["windows"]]
    test_windows = [w for p in preprocess_dataset(test_ds) for w in p["windows"]]
    print(f"Windows: {len(train_windows)} train ({args.train_driver}) / {len(test_windows)} test ({args.test_driver})\n")

    # ------------------------------------------------------------
    # Window-based comparison (Baseline DCT vs JPEG-DCT vs RVQ)
    # ------------------------------------------------------------
    print("=" * 108)
    print(f"WINDOW CODECS ({args.gp} 2024 - {args.test_driver}, 128 x 5 window = 2560 B FP32 / 640 B INT8)")
    print("=" * 108)
    print(f"{'Codec':<28} | {'Bytes':>6} | {'CR(32)':>6} | {'vsI8':>5} | {'Spd':>6} | {'RPM':>6} | {'Thr':>6} | {'Brk':>6} | {'Gear':>6} | {'Enc ms':>6}")
    print("-" * 108)

    # Current winners from spectral_codec.py
    c_base = CodecConfig(basis="dct", k_speed=16, k_rpm=52, k_throttle=40)
    eval_window_fn("DCT (16,52,40) int8", test_windows, lambda w: encode_window(w, c_base), decode_window)

    c_r8 = CodecConfig(basis="dct", k_speed=16, k_rpm=52, k_throttle=32, throttle_top_r=8)
    eval_window_fn("DCT (16,52,32)+r8 int8", test_windows, lambda w: encode_window(w, c_r8), decode_window)

    # #1 JPEG-style per-frequency bit-packing
    j_cfg = JpegCodecConfig(k_speed=16, k_rpm=52, k_throttle=32, throttle_top_r=8)
    eval_window_fn("1. JPEG-DCT (16,52,32)+r8", test_windows, lambda w: encode_jpeg_window(w, j_cfg), lambda b: decode_jpeg_window(b, j_cfg))

    j_tight = JpegCodecConfig(
        k_speed=16,
        k_rpm=52,
        k_throttle=40,
        throttle_top_r=0,
        bands_speed=((6, 7), (16, 4)),
        bands_rpm=((8, 7), (24, 5), (52, 3)),
        bands_throttle=((8, 7), (24, 4), (40, 3)),
    )
    eval_window_fn("1. JPEG-DCT (16,52,40) tight", test_windows, lambda w: encode_jpeg_window(w, j_tight), lambda b: decode_jpeg_window(b, j_tight))

    # #3 RVQ maneuver codebook (fit on train_driver, tested on unseen test_driver)
    t_fit = time.perf_counter()
    rvq = RVQCodec.fit(train_windows, sub_len=16, num_stages=8, codebook_size=256, iters=18, seed=42)
    fit_s = time.perf_counter() - t_fit
    for stages in [1, 2, 4, 6, 8]:
        eval_window_fn(
            f"3. RVQ sub=16 stages={stages}",
            test_windows,
            lambda w, s=stages: rvq.encode_window(w, num_stages=s),
            rvq.decode_window,
        )
    print("=" * 108)
    print(f"* RVQ codebooks fit on {args.train_driver} in {fit_s:.2f}s (sub_len=16 -> 8 chunks/window, 1 byte/chunk/stage).\n")

    # ------------------------------------------------------------
    # #2 Reference-Lap Differential Coding (Full distance-aligned laps)
    # ------------------------------------------------------------
    ref_cfg = RefLapConfig(grid_points=512)
    train_laps, lengths = [], []
    for sample in train_ds:
        arr, d_len = resample_lap_by_distance(sample["telemetry"], grid_points=ref_cfg.grid_points)
        if d_len > 1000.0:  # ignore incomplete/pit-shortened outliers
            train_laps.append(arr)
            lengths.append(d_len)

    if not train_laps:
        print("Skipping Ref-Lap benchmark (no valid full laps found).")
        return

    track_len = float(np.median(lengths))
    train_laps = [resample_lap_by_distance(s["telemetry"], ref_cfg.grid_points, track_len)[0] for s in train_ds]
    test_laps = [resample_lap_by_distance(s["telemetry"], ref_cfg.grid_points, track_len)[0] for s in test_ds]

    # Build reference lap from train_driver (median ignores single-lap glitches)
    ref_lap = build_reference_lap(train_laps)

    sizes_all, sizes_delta, times = [], [], []
    delta_count = 0
    ps_all = {ch: [] for ch in CHANNELS}
    ps_delta = {ch: [] for ch in CHANNELS}
    for lap in test_laps:
        t0 = time.perf_counter()
        payload, used_delta = encode_lap_delta(lap, ref_lap, ref_cfg)
        times.append((time.perf_counter() - t0) * 1000.0)
        recon = decode_lap_delta(payload, ref_lap)
        sizes_all.append(len(payload))
        if used_delta:
            delta_count += 1
            sizes_delta.append(len(payload))
        for i, ch in enumerate(CHANNELS):
            val = psnr(lap[:, i], recon[:, i])
            ps_all[ch].append(val)
            if used_delta:
                ps_delta[ch].append(val)

    orig_lap_b = ref_cfg.grid_points * len(CHANNELS) * 4
    print("=" * 108)
    print(f"2. REFERENCE-LAP DIFFERENTIAL CODING ({args.gp} 2024, ref={args.train_driver}, test={args.test_driver}, {ref_cfg.grid_points} pts = {orig_lap_b} B FP32)")
    print("=" * 108)
    print(f"{'Subset':<28} | {'Bytes':>6} | {'CR(32)':>6} | {'vsI8':>5} | {'Spd':>6} | {'RPM':>6} | {'Thr':>6} | {'Brk':>6} | {'Gear':>6} | {'Enc ms':>6}")
    print("-" * 108)
    if sizes_delta:
        print_row(f"Delta laps ({delta_count}/{len(test_laps)})", float(np.mean(sizes_delta)), orig_lap_b, ps_delta, float(np.mean(times)))
    print_row(f"All laps (incl. fallback)", float(np.mean(sizes_all)), orig_lap_b, ps_all, float(np.mean(times)))
    print("=" * 108)
    print(f"* Median track length: {track_len:.0f} m ({track_len/ref_cfg.grid_points:.1f} m/sample).")


if __name__ == "__main__":
    main()
