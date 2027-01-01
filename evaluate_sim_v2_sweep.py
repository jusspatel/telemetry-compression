"""
Sweep v2 high-rate codec (JPEG-DCT + rANS for Speed/RPM, 3-State n-bit for
Throttle & continuous trail-braking Brake, exact events for nGear) on 100 Hz
Assetto Corsa Zandvoort telemetry.
"""

from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd

from src.config import CHANNELS
from src.sim_v2_codec import SimV2Config, decode_sim_v2, encode_sim_v2, fit_sim_v2_tables


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a - b) ** 2))
    if mse == 0.0:
        return float("inf")
    r = float(np.max(a) - np.min(a)) or 1.0
    return 20.0 * math.log10(r) - 10.0 * math.log10(mse)


def fmt(v: float) -> str:
    return "   inf" if v == float("inf") else f"{v:6.2f}"


def run_sweep(arr: np.ndarray, L: int) -> None:
    n = (len(arr) // L) * L
    ws = [arr[i : i + L] for i in range(0, n, L)]
    sp = int(len(ws) * 0.3)
    tr, te = ws[:sp], ws[sp:]
    orig_b = L * len(CHANNELS) * 4

    print(f"\n=== 100 Hz Zandvoort (L={L} = {L/100:.2f}s latency | {orig_b} B FP32 | {len(te)} test windows) ===")
    print(f"{'Config (kS,kR,tB,bB)':<22} | {'Bytes':>6} | {'CR(32)':>6} | {'vsI8':>5} | {'Spd':>6} | {'RPM':>6} | {'Thr':>6} | {'Brk':>6} | {'Gear':>6} | {'Enc ms':>6}")
    print("-" * 102)

    cfgs = [
        (6, 12, 5, 5),
        (8, 16, 5, 5),
        (8, 20, 5, 5),
        (10, 24, 5, 5),
        (12, 32, 5, 5),
        (16, 52, 5, 5),
        (8, 20, 6, 6),
        (10, 24, 6, 6),
    ]
    for ks, kr, tb, bb in cfgs:
        cfg = SimV2Config(k_speed=ks, k_rpm=kr, throttle_bits=tb, brake_bits=bb, seq_len=L)
        tabs = fit_sim_v2_tables(tr, cfg)
        sz, ts = [], []
        ps = {ch: [] for ch in CHANNELS}
        for w in te:
            t0 = time.perf_counter()
            p = encode_sim_v2(w, tabs, cfg)
            ts.append((time.perf_counter() - t0) * 1000.0)
            r = decode_sim_v2(p, tabs)
            sz.append(len(p))
            for i, ch in enumerate(CHANNELS):
                ps[ch].append(psnr(w[:, i], r[:, i]))
        ab = float(np.mean(sz))

        def ap(ch: str) -> float:
            f = [v for v in ps[ch] if v != float("inf")]
            return float(np.mean(f)) if f else float("inf")

        name = f"({ks:2d},{kr:2d},t{tb}b,b{bb}b)"
        print(
            f"{name:<22} | {ab:6.1f} | {orig_b/ab:5.1f}x | {(orig_b/4)/ab:4.1f}x | "
            f"{fmt(ap('Speed'))} | {fmt(ap('RPM'))} | {fmt(ap('Throttle'))} | "
            f"{fmt(ap('Brake'))} | {fmt(ap('nGear'))} | {float(np.mean(ts)):6.3f}"
        )


def main() -> None:
    df = pd.read_csv("data/zandvoort_100hz.csv")
    arr = np.stack(
        [
            df["speed_kmh"].to_numpy(dtype=np.float32),
            df["rpms"].to_numpy(dtype=np.float32),
            df["throttle"].to_numpy(dtype=np.float32) * 100.0,
            df["brake"].to_numpy(dtype=np.float32),
            df["gear"].to_numpy(dtype=np.float32),
        ],
        axis=1,
    )
    arr = arr[np.all(np.isfinite(arr), axis=1)]
    print(f"Loaded {len(arr):,} samples ({len(arr)/100:.1f}s) from data/zandvoort_100hz.csv")

    run_sweep(arr, 128)
    run_sweep(arr, 256)


if __name__ == "__main__":
    main()
