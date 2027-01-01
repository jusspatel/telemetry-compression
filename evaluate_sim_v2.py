"""
v2 High-Rate Sim Telemetry Benchmark (100 Hz Assetto Corsa — Zandvoort, McLaren F1 GTR).

At 100 Hz, WINDOW_SIZE=128 is only 1.28 seconds of delay (vs 25.6s on FastF1 5 Hz!),
and Speed / RPM / Throttle / Brake / nGear are all sampled on the exact same physics tick.

Compares on held-out laps (zero leakage — first 30% fit, last 70% test):
  1. Uniform int8 DCT (16,52,32)+r8
  2. JPEG-DCT + rANS + 3-State 5-bit Throttle  (v1 champion!)
  3. Gear-Ratio RPM + DCT + 3-State 5-bit Throttle (re-testing our FastF1 hypothesis on synced 100 Hz!)
  4. SDT (Swinging Door Trending) for 100 Hz RPM (at tol=100, 150 RPM)
  5. Window-length sweep (64 = 0.64s, 128 = 1.28s, 256 = 2.56s)
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_rpm_sdt import pack_sdt_rpm
from src.config import CHANNELS
from src.jpeg_dct_codec import JpegCodecConfig, decode_jpeg_window, encode_jpeg_window
from src.rans_jpeg_codec import (
    RANSJpegConfig,
    decode_rans_jpeg_window,
    encode_rans_jpeg_window,
    fit_rans_tables,
)
from src.spectral_codec import CodecConfig, decode_window, encode_window, fit_gear_ratios


def psnr(orig: np.ndarray, recon: np.ndarray) -> float:
    mse = float(np.mean((orig - recon) ** 2))
    if mse == 0.0:
        return float("inf")
    rng = float(np.max(orig) - np.min(orig)) or 1.0
    return 20.0 * math.log10(rng) - 10.0 * math.log10(mse)


def fmt(v: float) -> str:
    return "   inf" if v == float("inf") else f"{v:6.2f}"


def load_core_array(csv_path: Path) -> tuple[np.ndarray, bool]:
    """
    Map Zandvoort CSV columns into [Speed, RPM, Throttle, Brake, nGear] float32.
    Returns (array of shape (N, 5), is_brake_continuous).
    """
    df = pd.read_csv(csv_path)
    col_map = {
        "Speed": ["speed_kmh", "Speed", "speed"],
        "RPM": ["rpms", "RPM", "rpm"],
        "Throttle": ["throttle", "Throttle"],
        "Brake": ["brake", "Brake"],
        "nGear": ["gear", "nGear"],
    }

    picked = {}
    for ch, candidates in col_map.items():
        found = next((c for c in candidates if c in df.columns), None)
        if found is None:
            raise KeyError(f"Could not find column for '{ch}' in {df.columns.tolist()}")
        picked[ch] = df[found].to_numpy(dtype=np.float32)

    # Assetto Corsa stores throttle in [0, 1]; scale to [0, 100] to match v1 codecs
    if float(np.nanmax(picked["Throttle"])) <= 1.5:
        picked["Throttle"] = picked["Throttle"] * 100.0

    # Handle Assetto Corsa negative/offset gear cleanly (e.g. -1=R, 0=N, 1..6 -> shift +1 if needed)
    g_min = float(np.nanmin(picked["nGear"]))
    if g_min < 0:
        picked["nGear"] = picked["nGear"] - g_min

    # Detect whether Brake is continuous pedal pressure (0..1) or binary {0, 1}
    uniq_b = np.unique(np.round(picked["Brake"], 3))
    is_brake_cont = len(uniq_b) > 2

    arr = np.stack([picked[ch] for ch in CHANNELS], axis=1)
    # Drop any NaN rows
    valid = np.all(np.isfinite(arr), axis=1)
    arr = arr[valid]

    print(f"Loaded {len(arr):,} valid 100 Hz samples ({len(arr) / 100.0:.1f}s of driving)")
    print(f"  Speed: [{arr[:,0].min():.1f}, {arr[:,0].max():.1f}] | RPM: [{arr[:,1].min():.0f}, {arr[:,1].max():.0f}]")
    print(f"  Throttle: [{arr[:,2].min():.1f}, {arr[:,2].max():.1f}] | Brake unique: {len(uniq_b)} ({'continuous' if is_brake_cont else 'binary'})")
    print(f"  nGear unique: {np.unique(arr[:,4]).astype(int).tolist()}\n")
    return arr, is_brake_cont


def make_windows(arr: np.ndarray, window_size: int) -> list[np.ndarray]:
    n = (len(arr) // window_size) * window_size
    return [arr[i : i + window_size] for i in range(0, n, window_size)]


def eval_codec(name: str, windows: list[np.ndarray], win_len: int, enc_fn, dec_fn) -> None:
    orig_b = win_len * len(CHANNELS) * 4
    sizes, times = [], []
    ps = {ch: [] for ch in CHANNELS}
    for w in windows:
        t0 = time.perf_counter()
        p = enc_fn(w)
        times.append((time.perf_counter() - t0) * 1000.0)
        r = dec_fn(p)
        sizes.append(len(p))
        for i, ch in enumerate(CHANNELS):
            ps[ch].append(psnr(w[:, i], r[:, i]))
    avg_b = float(np.mean(sizes))
    def ap(ch):
        f = [v for v in ps[ch] if v != float("inf")]
        return float(np.mean(f)) if f else float("inf")
    print(
        f"{name:<32} | {avg_b:6.1f} | {orig_b/avg_b:5.1f}x | {(orig_b/4)/avg_b:4.1f}x | "
        f"{fmt(ap('Speed'))} | {fmt(ap('RPM'))} | {fmt(ap('Throttle'))} | "
        f"{fmt(ap('Brake'))} | {fmt(ap('nGear'))} | {float(np.mean(times)):6.3f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark codecs on 100 Hz sim telemetry")
    parser.add_argument("--csv", type=str, default="data/zandvoort_100hz.csv")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"{csv_path} not found. Run: python download_zandvoort.py")

    arr, is_brake_cont = load_core_array(csv_path)
    if is_brake_cont:
        print("NOTE: Brake is continuous pedal pressure [0..1] in Assetto Corsa (v1 event coder rounds to {0,1}).\n")

    # ------------------------------------------------------------
    # PART 1: L = 128 (1.28 seconds live latency at 100 Hz!)
    # ------------------------------------------------------------
    ws128 = make_windows(arr, 128)
    split = max(1, int(len(ws128) * 0.3))
    train_ws, test_ws = ws128[:split], ws128[split:]
    gear_ratios = fit_gear_ratios(train_ws)
    print(f"Split (L=128 = 1.28s): {len(train_ws)} train / {len(test_ws)} test windows")
    print("Fitted 100 Hz gear ratios:", {g: round(float(gear_ratios[g]), 1) for g in range(1, 9) if gear_ratios[g] > 0}, "\n")

    rcfg_def = RANSJpegConfig(k_speed=16, k_rpm=52, throttle_mode="3state", throttle_partial_bits=5)
    tabs_def = fit_rans_tables(train_ws, rcfg_def)

    rcfg_dct = RANSJpegConfig(k_speed=16, k_rpm=52, k_throttle=32, throttle_top_r=8, throttle_mode="dct")
    tabs_dct = fit_rans_tables(train_ws, rcfg_dct)

    print("=" * 116)
    print("PART 1: 100 Hz SIM TELEMETRY (L=128 -> 1.28s latency | 2560 B FP32 / 640 B INT8)")
    print("=" * 116)
    print(f"{'Codec':<32} | {'Bytes':>6} | {'CR(32)':>6} | {'vsI8':>5} | {'Spd':>6} | {'RPM':>6} | {'Thr':>6} | {'Brk':>6} | {'Gear':>6} | {'Enc ms':>6}")
    print("-" * 116)

    c_dct = CodecConfig(basis="dct", k_speed=16, k_rpm=52, k_throttle=32, throttle_top_r=8)
    eval_codec("DCT (16,52,32)+r8 int8", test_ws, 128, lambda w: encode_window(w, c_dct), decode_window)

    # Re-test Gear-Ratio RPM on synced 100 Hz physics ticks!
    for kr in [8, 12, 16]:
        c_gr = CodecConfig(basis="dct", k_speed=16, k_rpm=kr, k_throttle=32, throttle_top_r=8, use_gear_ratio_rpm=True)
        eval_codec(
            f"GR+DCT (16,{kr:2d},32)+r8 int8",
            test_ws,
            128,
            lambda w, c=c_gr: encode_window(w, c, gear_ratios=gear_ratios),
            lambda b: decode_window(b, gear_ratios=gear_ratios),
        )

    j_cfg = JpegCodecConfig(k_speed=16, k_rpm=52, k_throttle=32, throttle_top_r=8)
    eval_codec("JPEG-DCT (16,52,32)+r8", test_ws, 128, lambda w: encode_jpeg_window(w, j_cfg), lambda b: decode_jpeg_window(b, j_cfg))
    eval_codec("JPEG-DCT+rANS (16,52,32)+r8", test_ws, 128, lambda w: encode_rans_jpeg_window(w, tabs_dct, rcfg_dct), lambda b: decode_rans_jpeg_window(b, tabs_dct, rcfg_dct))
    eval_codec("rANS + 3-State 5b (v1 champ)", test_ws, 128, lambda w: encode_rans_jpeg_window(w, tabs_def, rcfg_def), lambda b: decode_rans_jpeg_window(b, tabs_def, rcfg_def))
    print("=" * 116 + "\n")

    # ------------------------------------------------------------
    # PART 2: 100 Hz RPM-ONLY check (JPEG-DCT+rANS vs SDT)
    # ------------------------------------------------------------
    r_i = CHANNELS.index("RPM")
    print("=" * 72)
    print("PART 2: 100 Hz RPM ONLY — JPEG-DCT+rANS vs SDT (1.28s window)")
    print("=" * 72)
    print(f"{'Method':<26} | {'RPM B':>6} | {'PSNR':>7} | {'MAE':>6} | {'MaxErr':>7}")
    print("-" * 72)
    from src.rans_jpeg_codec import _quantize_channel_banded, rans_encode
    rb, rp, rm, rx = [], [], [], []
    for w in test_ws:
        rpm = w[:, r_i]
        dc, sc, syms = _quantize_channel_banded(rpm, rcfg_def.k_rpm, rcfg_def.bands_rpm)
        rb.append(3 + 2 * len(sc) + len(rans_encode([(s, tabs_def[nb]) for (s, nb) in syms])))
        p_j = encode_jpeg_window(w, j_cfg)
        rec = decode_jpeg_window(p_j, j_cfg)[:, r_i]
        e = np.abs(rpm - rec)
        rp.append(psnr(rpm, rec))
        rm.append(float(np.mean(e)))
        rx.append(float(np.max(e)))
    print(f"{'JPEG-DCT K=52 + rANS':<26} | {np.mean(rb):6.1f} | {np.mean(rp):7.2f} | {np.mean(rm):6.1f} | {np.mean(rx):7.1f}")
    for tol in [50.0, 100.0, 150.0, 200.0]:
        sb, sp, sm, sx = [], [], [], []
        for w in test_ws:
            rpm = w[:, r_i]
            p, rec, _ = pack_sdt_rpm(rpm, tol)
            e = np.abs(rpm - rec)
            sb.append(len(p))
            sp.append(psnr(rpm, rec))
            sm.append(float(np.mean(e)))
            sx.append(float(np.max(e)))
        print(f"{f'SDT tol={int(tol):3d} RPM':<26} | {np.mean(sb):6.1f} | {np.mean(sp):7.2f} | {np.mean(sm):6.1f} | {np.mean(sx):7.1f}")
    print("=" * 72 + "\n")

    # ------------------------------------------------------------
    # PART 3: Window-Length Sweep at 100 Hz (0.64s / 1.28s / 2.56s)
    # ------------------------------------------------------------
    print("=" * 94)
    print("PART 3: 100 Hz WINDOW-LENGTH SWEEP (<=256 to match uint8 event indices)")
    print("=" * 94)
    print(f"{'Window L (delay)':<20} | {'Bytes':>6} | {'CR(32)':>6} | {'Spd':>6} | {'RPM':>6} | {'Thr':>6} | {'Brk':>6} | {'Gear':>6}")
    print("-" * 94)
    for L in [64, 128, 256]:
        ws_l = make_windows(arr, L)
        test_l = ws_l[max(1, int(len(ws_l) * 0.3)) :]
        c_l = CodecConfig(
            basis="dct",
            k_speed=max(8, L // 8),
            k_rpm=max(16, L // 4),
            k_throttle=max(16, L // 6),
            throttle_top_r=0,
            seq_len=L,
        )
        orig_l = L * len(CHANNELS) * 4
        sz = []
        ps_l = {ch: [] for ch in CHANNELS}
        for w in test_l:
            p = encode_window(w, c_l)
            r = decode_window(p)
            sz.append(len(p))
            for i, ch in enumerate(CHANNELS):
                ps_l[ch].append(psnr(w[:, i], r[:, i]))
        ab = float(np.mean(sz))
        def ap_l(ch):
            f = [v for v in ps_l[ch] if v != float("inf")]
            return float(np.mean(f)) if f else float("inf")
        print(
            f"{f'L={L} ({L/100:.2f}s)':<20} | {ab:6.1f} | {orig_l/ab:5.1f}x | "
            f"{fmt(ap_l('Speed'))} | {fmt(ap_l('RPM'))} | {fmt(ap_l('Throttle'))} | "
            f"{fmt(ap_l('Brake'))} | {fmt(ap_l('nGear'))}"
        )
    print("=" * 94)


if __name__ == "__main__":
    main()
