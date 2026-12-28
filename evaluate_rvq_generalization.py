"""
1. RVQ Unseen-Track Generalization Stress Test
   - Fits RVQ codebooks on Silverstone + Monza (LEC)
   - Tests on:
       * Silverstone (SAI)  -> seen track, unseen driver
       * Spain (SAI)        -> UNSEEN medium/high-speed track
       * Monaco (LEC)       -> UNSEEN tight street circuit (worst-case!)
   - Compares directly against zero-codebook JPEG-DCT (16,52,40) tight

2. Reference-Lap Delta Fix Ablation (Silverstone 2024 - SAI)
   - Old:  ref=LEC,          (24, 40, 36)
   - FixA: ref=SAI (laps 2-5), (24, 40, 36)        [same-driver only]
   - FixB: ref=SAI (laps 2-5), (32, 96, 80)        [+ mode budget]
   - FixC: ref=SAI (laps 2-5), (32, 96, 48) + r24  [+ sparse braking spikes]
"""

from __future__ import annotations

import math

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


def psnr(orig: np.ndarray, recon: np.ndarray) -> float:
    mse = float(np.mean((orig - recon) ** 2))
    if mse == 0.0:
        return float("inf")
    rng = float(np.max(orig) - np.min(orig)) or 1.0
    return 20.0 * math.log10(rng) - 10.0 * math.log10(mse)


def fmt(v: float) -> str:
    return "   inf" if v == float("inf") else f"{v:6.2f}"


def eval_windows(label: str, windows: list[np.ndarray], enc_fn, dec_fn) -> None:
    orig_b = WINDOW_SIZE * len(CHANNELS) * 4
    sizes = []
    ps = {ch: [] for ch in CHANNELS}
    for w in windows:
        w32 = w.astype(np.float32)
        p = enc_fn(w32)
        r = dec_fn(p)
        sizes.append(len(p))
        for i, ch in enumerate(CHANNELS):
            ps[ch].append(psnr(w32[:, i], r[:, i]))
    avg_b = float(np.mean(sizes))
    def avg_p(ch):
        f = [v for v in ps[ch] if v != float("inf")]
        return float(np.mean(f)) if f else float("inf")
    print(
        f"{label:<32} | {avg_b:6.1f} | {orig_b/avg_b:5.1f}x | "
        f"{fmt(avg_p('Speed'))} | {fmt(avg_p('RPM'))} | {fmt(avg_p('Throttle'))} | "
        f"{fmt(avg_p('Brake'))} | {fmt(avg_p('nGear'))}"
    )


def load_windows(year: int, gp: str, driver: str) -> list[np.ndarray]:
    ds = load_driver_telemetry(year, gp, "R", driver, min_samples=20)
    return [w for p in preprocess_dataset(ds) for w in p["windows"]]


def eval_ref_lap(label: str, test_laps: list[np.ndarray], ref_lap: np.ndarray, cfg: RefLapConfig) -> None:
    orig_b = cfg.grid_points * len(CHANNELS) * 4
    sizes = []
    used_n = 0
    ps = {ch: [] for ch in CHANNELS}
    for lap in test_laps:
        p, used = encode_lap_delta(lap, ref_lap, cfg)
        r = decode_lap_delta(p, ref_lap)
        sizes.append(len(p))
        used_n += int(used)
        for i, ch in enumerate(CHANNELS):
            ps[ch].append(psnr(lap[:, i], r[:, i]))
    avg_b = float(np.mean(sizes))
    def avg_p(ch):
        f = [v for v in ps[ch] if v != float("inf")]
        return float(np.mean(f)) if f else float("inf")
    print(
        f"{label:<36} | {used_n:2d}/{len(test_laps):2d} | {avg_b:6.1f} | {orig_b/avg_b:5.1f}x | "
        f"{fmt(avg_p('Speed'))} | {fmt(avg_p('RPM'))} | {fmt(avg_p('Throttle'))} | "
        f"{fmt(avg_p('Brake'))} | {fmt(avg_p('nGear'))}"
    )


def main() -> None:
    # ------------------------------------------------------------
    # PART 1: RVQ Unseen-Track Generalization Stress Test
    # ------------------------------------------------------------
    print("Loading train tracks for RVQ (Silverstone + Monza, LEC)...")
    train_ws = load_windows(2024, "Silverstone", "LEC") + load_windows(2024, "Monza", "LEC")
    rvq = RVQCodec.fit(train_ws, sub_len=16, num_stages=8, codebook_size=256, iters=20, seed=42)
    cb_kb_fp32 = sum(cb.nbytes for cb in rvq.codebooks) / 1024.0
    print(f"RVQ trained on {len(train_ws)} windows | Codebook size: {cb_kb_fp32:.1f} KB FP32 (~{cb_kb_fp32/4:.1f} KB INT8)\n")

    test_sets = []
    for label, gp, drv in [
        ("Silverstone SAI (seen track)", "Silverstone", "SAI"),
        ("Spain SAI (UNSEEN track)", "Spain", "SAI"),
        ("Monaco LEC (UNSEEN street)", "Monaco", "LEC"),
    ]:
        try:
            ws = load_windows(2024, gp, drv)
            if ws:
                test_sets.append((label, ws))
        except Exception as e:
            print(f"Skipped {label}: {e}")

    j_tight = JpegCodecConfig(
        k_speed=16,
        k_rpm=52,
        k_throttle=40,
        throttle_top_r=0,
        bands_speed=((6, 7), (16, 4)),
        bands_rpm=((8, 7), (24, 5), (52, 3)),
        bands_throttle=((8, 7), (24, 4), (40, 3)),
    )

    print("=" * 92)
    print("PART 1: RVQ UNSEEN-TRACK GENERALIZATION (Trained: Silverstone + Monza LEC)")
    print("=" * 92)
    print(f"{'Track / Codec':<32} | {'Bytes':>6} | {'CR(32)':>6} | {'Spd':>6} | {'RPM':>6} | {'Thr':>6} | {'Brk':>6} | {'Gear':>6}")
    print("-" * 92)
    for label, ws in test_sets:
        print(f"-- {label} ({len(ws)} windows) --")
        eval_windows("  JPEG-DCT (no codebook)", ws, lambda w: encode_jpeg_window(w, j_tight), lambda b: decode_jpeg_window(b, j_tight))
        for st in [4, 8]:
            eval_windows(f"  RVQ stages={st}", ws, lambda w, s=st: rvq.encode_window(w, num_stages=s), rvq.decode_window)
    print("=" * 92 + "\n")

    # ------------------------------------------------------------
    # PART 2: Reference-Lap Delta Fix Ablation (Silverstone 2024)
    # ------------------------------------------------------------
    lec_ds = load_driver_telemetry(2024, "Silverstone", "R", "LEC", min_samples=20)
    sai_ds = load_driver_telemetry(2024, "Silverstone", "R", "SAI", min_samples=20)
    grid = 512

    lengths = [resample_lap_by_distance(s["telemetry"], grid)[1] for s in lec_ds]
    track_len = float(np.median([d for d in lengths if d > 1000.0]))
    lec_laps = [resample_lap_by_distance(s["telemetry"], grid, track_len)[0] for s in lec_ds]
    sai_laps = [resample_lap_by_distance(s["telemetry"], grid, track_len)[0] for s in sai_ds]

    ref_lec = build_reference_lap(lec_laps)
    # Same-driver reference built ONLY from SAI's early green-flag laps (indices 1..4 -> Laps 2..5)
    ref_sai_early = build_reference_lap(sai_laps[1:5])
    sai_future = sai_laps[5:]

    print("=" * 102)
    print("PART 2: REFERENCE-LAP DELTA FIX ABLATION (Silverstone 2024, 512 pts = 10240 B FP32)")
    print("=" * 102)
    print(f"{'Config':<36} | {'Delta':>5} | {'Bytes':>6} | {'CR(32)':>6} | {'Spd':>6} | {'RPM':>6} | {'Thr':>6} | {'Brk':>6} | {'Gear':>6}")
    print("-" * 102)
    eval_ref_lap("Old: ref=LEC (24,40,36)", sai_laps, ref_lec, RefLapConfig(grid_points=grid, k_speed=24, k_rpm=40, k_throttle=36))
    eval_ref_lap("FixA: ref=SAI L2-5 (24,40,36)", sai_future, ref_sai_early, RefLapConfig(grid_points=grid, k_speed=24, k_rpm=40, k_throttle=36))
    eval_ref_lap("FixB: ref=SAI L2-5 (32,96,80)", sai_future, ref_sai_early, RefLapConfig(grid_points=grid, k_speed=32, k_rpm=96, k_throttle=80))
    eval_ref_lap("FixC: ref=SAI L2-5 (32,96,48)+r24", sai_future, ref_sai_early, RefLapConfig(grid_points=grid, k_speed=32, k_rpm=96, k_throttle=48, throttle_top_r=24))
    print("=" * 102)


if __name__ == "__main__":
    main()
