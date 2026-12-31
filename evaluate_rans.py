"""
Benchmark lossless rANS entropy coding stacked on top of JPEG-DCT across
seen and UNSEEN tracks (Silverstone, Spain, Monaco).

Probability tables are fit ONCE on Silverstone + Monza (LEC) and tested on:
  - Silverstone SAI (seen track, unseen driver)
  - Spain SAI       (UNSEEN track)
  - Monaco LEC      (UNSEEN street circuit)
"""

from __future__ import annotations

import math
import time

import numpy as np

from src.config import CHANNELS, WINDOW_SIZE
from src.ingestion import load_driver_telemetry
from src.jpeg_dct_codec import JpegCodecConfig, decode_jpeg_window, encode_jpeg_window
from src.preprocessing import preprocess_dataset
from src.rans_jpeg_codec import (
    RANSJpegConfig,
    decode_rans_jpeg_window,
    encode_rans_jpeg_window,
    fit_rans_tables,
)


def psnr(orig: np.ndarray, recon: np.ndarray) -> float:
    mse = float(np.mean((orig - recon) ** 2))
    if mse == 0.0:
        return float("inf")
    rng = float(np.max(orig) - np.min(orig)) or 1.0
    return 20.0 * math.log10(rng) - 10.0 * math.log10(mse)


def fmt(v: float) -> str:
    return "   inf" if v == float("inf") else f"{v:6.2f}"


def load_windows(year: int, gp: str, driver: str) -> list[np.ndarray]:
    ds = load_driver_telemetry(year, gp, "R", driver, min_samples=20)
    return [w for p in preprocess_dataset(ds) for w in p["windows"]]


def eval_pair(name: str, windows: list[np.ndarray], j_cfg: JpegCodecConfig, r_cfg: RANSJpegConfig, tables) -> None:
    orig_b = WINDOW_SIZE * len(CHANNELS) * 4

    def run(label: str, enc_fn, dec_fn):
        sizes, times = [], []
        ps = {ch: [] for ch in CHANNELS}
        for w in windows:
            w32 = w.astype(np.float32)
            t0 = time.perf_counter()
            p = enc_fn(w32)
            times.append((time.perf_counter() - t0) * 1000.0)
            r = dec_fn(p)
            sizes.append(len(p))
            for i, ch in enumerate(CHANNELS):
                ps[ch].append(psnr(w32[:, i], r[:, i]))
        avg_b = float(np.mean(sizes))
        def ap(ch):
            f = [v for v in ps[ch] if v != float("inf")]
            return float(np.mean(f)) if f else float("inf")
        print(
            f"{label:<30} | {avg_b:6.1f} | {orig_b/avg_b:5.1f}x | {(orig_b/4)/avg_b:4.1f}x | "
            f"{fmt(ap('Speed'))} | {fmt(ap('RPM'))} | {fmt(ap('Throttle'))} | "
            f"{fmt(ap('Brake'))} | {fmt(ap('nGear'))} | {float(np.mean(times)):6.3f}"
        )
        return avg_b

    b_j = run(f"{name} JPEG-DCT", lambda w: encode_jpeg_window(w, j_cfg), lambda b: decode_jpeg_window(b, j_cfg))
    b_r = run(f"{name} + rANS", lambda w: encode_rans_jpeg_window(w, tables, r_cfg), lambda b: decode_rans_jpeg_window(b, tables, r_cfg))
    print(f"  -> rANS delta: {b_r - b_j:+.1f} B ({(b_r / b_j - 1.0) * 100:+.1f}% vs fixed bit-packing)")


def main() -> None:
    print("Fitting rANS probability tables on Silverstone + Monza (LEC)...")
    train_ws = load_windows(2024, "Silverstone", "LEC") + load_windows(2024, "Monza", "LEC")

    default_j = JpegCodecConfig(k_speed=16, k_rpm=52, k_throttle=32, throttle_top_r=8)
    default_r = RANSJpegConfig(k_speed=16, k_rpm=52, k_throttle=32, throttle_top_r=8)
    tabs_def = fit_rans_tables(train_ws, default_r)

    tight_bands_s = ((6, 7), (16, 4))
    tight_bands_r = ((8, 7), (24, 5), (52, 3))
    tight_bands_t = ((8, 7), (24, 4), (40, 3))
    tight_j = JpegCodecConfig(
        k_speed=16, k_rpm=52, k_throttle=40, throttle_top_r=0,
        bands_speed=tight_bands_s, bands_rpm=tight_bands_r, bands_throttle=tight_bands_t,
    )
    tight_r = RANSJpegConfig(
        k_speed=16, k_rpm=52, k_throttle=40, throttle_top_r=0,
        bands_speed=tight_bands_s, bands_rpm=tight_bands_r, bands_throttle=tight_bands_t,
    )
    tabs_tight = fit_rans_tables(train_ws, tight_r)

    total_syms = sum(len(t.freq) for t in tabs_def.values())
    print(f"rANS tables built ({len(tabs_def)} bit-width tables, {total_syms} total entries).\n")

    test_sets = []
    for label, gp, drv in [
        ("Silverstone SAI", "Silverstone", "SAI"),
        ("Spain SAI*", "Spain", "SAI"),
        ("Monaco LEC*", "Monaco", "LEC"),
    ]:
        try:
            ws = load_windows(2024, gp, drv)
            if ws:
                test_sets.append((label, ws))
        except Exception as e:
            print(f"Skipped {label}: {e}")

    print("=" * 112)
    print("JPEG-DCT vs JPEG-DCT + rANS  (* = completely UNSEEN track; 128 x 5 = 2560 B FP32)")
    print("=" * 112)
    print(f"{'Track / Codec':<30} | {'Bytes':>6} | {'CR(32)':>6} | {'vsI8':>5} | {'Spd':>6} | {'RPM':>6} | {'Thr':>6} | {'Brk':>6} | {'Gear':>6} | {'Enc ms':>6}")
    print("-" * 112)
    print("-- Preset A: (16, 52, 32)+r8 --")
    for label, ws in test_sets:
        eval_pair(label, ws, default_j, default_r, tabs_def)
    print("-" * 112)
    print("-- Preset B: (16, 52, 40) tight --")
    for label, ws in test_sets:
        eval_pair(label, ws, tight_j, tight_r, tabs_tight)
    print("-" * 112)
    print("-- Preset C: JPEG-DCT + rANS + 3-State 5-bit Throttle (zero ringing!) --")
    cfg_3s5 = RANSJpegConfig(k_speed=16, k_rpm=52, throttle_mode="3state", throttle_partial_bits=5)
    for label, ws in test_sets:
        orig_b = WINDOW_SIZE * len(CHANNELS) * 4
        sizes, times = [], []
        ps = {ch: [] for ch in CHANNELS}
        for w in ws:
            w32 = w.astype(np.float32)
            t0 = time.perf_counter()
            p = encode_rans_jpeg_window(w32, tabs_def, cfg_3s5)
            times.append((time.perf_counter() - t0) * 1000.0)
            r = decode_rans_jpeg_window(p, tabs_def, cfg_3s5)
            sizes.append(len(p))
            for i, ch in enumerate(CHANNELS):
                ps[ch].append(psnr(w32[:, i], r[:, i]))
        avg_b = float(np.mean(sizes))
        def ap(ch):
            f = [v for v in ps[ch] if v != float("inf")]
            return float(np.mean(f)) if f else float("inf")
        print(
            f"{label + ' + 3-State 5b':<30} | {avg_b:6.1f} | {orig_b/avg_b:5.1f}x | {(orig_b/4)/avg_b:4.1f}x | "
            f"{fmt(ap('Speed'))} | {fmt(ap('RPM'))} | {fmt(ap('Throttle'))} | "
            f"{fmt(ap('Brake'))} | {fmt(ap('nGear'))} | {float(np.mean(times)):6.3f}"
        )
    print("=" * 112)


if __name__ == "__main__":
    main()
