"""
Evaluate Option 2 (True Spectral + Sparse Event Codec) side-by-side against:
  - DWT Baseline (src/wavelets.py)
  - Quantized Multi-Scale CNN Baseline (quantized_autoencoder.pth)
  - Hankel-basis Spectral Codec (honest ablation vs DCT-II)
  - DCT-II Spectral + Sparse Event Codec across a Rate-Distortion sweep
"""

import argparse
import math
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.ao.quantization as quant
from scipy.stats import pearsonr

from src.config import CHANNELS, WINDOW_SIZE
from src.ingestion import load_driver_telemetry
from src.model import TelemetryAutoencoder
from src.normalisation import denormalize_windows, normalize_windows
from src.preprocessing import preprocess_dataset
from src.spectral_codec import CodecConfig, decode_window, encode_window, fit_gear_ratios
from src.wavelets import compression_ratio, decompose_window, reconstruct_window, threshold_coefficients


def calculate_psnr(original, reconstructed):
    psnr_scores = {}
    for i, ch in enumerate(CHANNELS):
        orig_ch = original[:, i]
        recon_ch = reconstructed[:, i]
        mse = np.mean((orig_ch - recon_ch) ** 2)
        if mse == 0:
            psnr_scores[ch] = float("inf")
            continue
        data_range = np.max(orig_ch) - np.min(orig_ch)
        if data_range == 0:
            data_range = 1.0
        psnr_scores[ch] = 20 * math.log10(data_range) - 10 * math.log10(mse)
    return psnr_scores


def summarize_metrics(psnrs, maes, corrs, raw_bytes_list, zlib_bytes_list, enc_ms, dec_ms):
    original_fp32 = WINDOW_SIZE * len(CHANNELS) * 4
    original_int8 = WINDOW_SIZE * len(CHANNELS) * 1
    avg_raw_b = float(np.mean(raw_bytes_list))
    avg_zlib_b = float(np.mean(zlib_bytes_list))

    psnr_avg = {}
    for ch in CHANNELS:
        finite = [v for v in psnrs[ch] if v != float("inf")]
        psnr_avg[ch] = float(np.mean(finite)) if finite else float("inf")

    return {
        "raw_bytes": avg_raw_b,
        "zlib_bytes": avg_zlib_b,
        "raw_cr_fp32": original_fp32 / avg_raw_b,
        "zlib_cr_fp32": original_fp32 / avg_zlib_b,
        "zlib_cr_int8": original_int8 / avg_zlib_b,
        "psnr": psnr_avg,
        "mae": {ch: float(np.mean(maes[ch])) for ch in CHANNELS},
        "corr": {ch: float(np.mean(corrs[ch])) for ch in CHANNELS},
        "enc_ms": enc_ms,
        "dec_ms": dec_ms,
    }


def eval_codec(test_windows, cfg: CodecConfig, gear_ratios=None):
    psnrs = {ch: [] for ch in CHANNELS}
    maes = {ch: [] for ch in CHANNELS}
    corrs = {ch: [] for ch in CHANNELS}
    raw_sizes = []
    zlib_sizes = []
    enc_times = []
    dec_times = []

    for w in test_windows:
        w32 = w.astype(np.float32)
        t0 = time.perf_counter()
        raw = encode_window(w32, cfg, use_zlib=False, gear_ratios=gear_ratios)
        enc_times.append((time.perf_counter() - t0) * 1000.0)

        z = zlib.compress(raw, level=6)
        raw_sizes.append(len(raw))
        zlib_sizes.append(len(z))

        t1 = time.perf_counter()
        recon = decode_window(raw, compressed=False, gear_ratios=gear_ratios)
        dec_times.append((time.perf_counter() - t1) * 1000.0)

        p = calculate_psnr(w32, recon)
        for i, ch in enumerate(CHANNELS):
            psnrs[ch].append(p[ch])
            maes[ch].append(np.mean(np.abs(w32[:, i] - recon[:, i])))
            if np.std(w32[:, i]) < 1e-5 or np.std(recon[:, i]) < 1e-5:
                corrs[ch].append(1.0 if abs(np.mean(w32[:, i]) - np.mean(recon[:, i])) < 1e-3 else 0.0)
            else:
                r, _ = pearsonr(w32[:, i], recon[:, i])
                corrs[ch].append(r)

    return summarize_metrics(
        psnrs, maes, corrs, raw_sizes, zlib_sizes,
        float(np.mean(enc_times)), float(np.mean(dec_times)),
    )


def eval_dwt(test_windows):
    psnrs = {ch: [] for ch in CHANNELS}
    maes = {ch: [] for ch in CHANNELS}
    corrs = {ch: [] for ch in CHANNELS}
    crs = []
    throttle_idx = CHANNELS.index("Throttle")
    brake_idx = CHANNELS.index("Brake")
    ngear_idx = CHANNELS.index("nGear")
    orig_fp32 = WINDOW_SIZE * len(CHANNELS) * 4

    for w in test_windows:
        coeffs = decompose_window(w)
        thresh = threshold_coefficients(coeffs)
        recon = reconstruct_window(thresh, WINDOW_SIZE)
        recon[:, ngear_idx] = np.round(recon[:, ngear_idx])
        recon[:, throttle_idx] = np.clip(recon[:, throttle_idx], 0.0, 100.0)
        recon[:, brake_idx] = np.clip(recon[:, brake_idx], 0.0, 1.0)
        cr = compression_ratio(thresh)
        if cr != float("inf"):
            crs.append(cr)
        p = calculate_psnr(w, recon)
        for i, ch in enumerate(CHANNELS):
            psnrs[ch].append(p[ch])
            maes[ch].append(np.mean(np.abs(w[:, i] - recon[:, i])))
            if np.std(w[:, i]) < 1e-5 or np.std(recon[:, i]) < 1e-5:
                corrs[ch].append(1.0 if abs(np.mean(w[:, i]) - np.mean(recon[:, i])) < 1e-3 else 0.0)
            else:
                r, _ = pearsonr(w[:, i], recon[:, i])
                corrs[ch].append(r)

    avg_b = orig_fp32 / float(np.mean(crs))
    return summarize_metrics(psnrs, maes, corrs, [avg_b], [avg_b], float("nan"), float("nan"))


def eval_baseline_cnn(test_windows, path="quantized_autoencoder.pth"):
    stats = np.load("dataset_stats.npy", allow_pickle=True).item()
    model = TelemetryAutoencoder(latent_channels=4)
    model.eval()
    model.encoder.qconfig = quant.get_default_qat_qconfig("fbgemm")
    model.fuse_model(is_qat=False)
    quant.prepare(model.encoder, inplace=True)
    quant.convert(model.encoder, inplace=True)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=False))

    psnrs = {ch: [] for ch in CHANNELS}
    maes = {ch: [] for ch in CHANNELS}
    corrs = {ch: [] for ch in CHANNELS}
    raw_sizes = []
    zlib_sizes = []
    enc_times = []
    dec_times = []

    throttle_idx = CHANNELS.index("Throttle")
    brake_idx = CHANNELS.index("Brake")
    ngear_idx = CHANNELS.index("nGear")

    for w in test_windows:
        w_norm = normalize_windows(np.expand_dims(w, 0), stats)[0]
        tensor = torch.tensor(w_norm.transpose(1, 0)).unsqueeze(0).float()

        t0 = time.perf_counter()
        with torch.no_grad():
            latent = model.encoder(tensor)
        enc_times.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        with torch.no_grad():
            out_t = model.decoder(latent)
        dec_times.append((time.perf_counter() - t1) * 1000.0)

        l_min, l_max = latent.min(), latent.max()
        if l_max > l_min:
            lu8 = ((latent - l_min) / (l_max - l_min) * 255).round().byte().numpy()
        else:
            lu8 = torch.zeros_like(latent).byte().numpy()
        raw_sizes.append(4 * WINDOW_SIZE + 8)
        zlib_sizes.append(len(zlib.compress(lu8.tobytes())) + 8)

        recon_norm = out_t.squeeze(0).numpy().transpose(1, 0)
        recon = denormalize_windows(np.expand_dims(recon_norm, 0), stats)[0]
        recon[:, ngear_idx] = np.round(recon[:, ngear_idx])
        recon[:, throttle_idx] = np.clip(recon[:, throttle_idx], 0.0, 100.0)
        recon[:, brake_idx] = np.clip(recon[:, brake_idx], 0.0, 1.0)

        p = calculate_psnr(w, recon)
        for i, ch in enumerate(CHANNELS):
            psnrs[ch].append(p[ch])
            maes[ch].append(np.mean(np.abs(w[:, i] - recon[:, i])))
            if np.std(w[:, i]) < 1e-5 or np.std(recon[:, i]) < 1e-5:
                corrs[ch].append(1.0 if abs(np.mean(w[:, i]) - np.mean(recon[:, i])) < 1e-3 else 0.0)
            else:
                r, _ = pearsonr(w[:, i], recon[:, i])
                corrs[ch].append(r)

    return summarize_metrics(
        psnrs, maes, corrs, raw_sizes, zlib_sizes,
        float(np.mean(enc_times)), float(np.mean(dec_times)),
    )


def fmt_psnr(v):
    return "   inf" if v == float("inf") else f"{v:6.2f}"


def main():
    parser = argparse.ArgumentParser(description="Evaluate Spectral + Sparse Event Telemetry Codec")
    parser.add_argument("--gp", type=str, default="Silverstone")
    parser.add_argument("--driver", type=str, default="SAI")
    args = parser.parse_args()

    dataset = load_driver_telemetry(2024, args.gp, "R", args.driver, min_samples=20)
    processed = preprocess_dataset(dataset)
    test_windows = []
    for p in processed:
        test_windows.extend(p["windows"])
    print(f"Loaded {len(test_windows)} test windows ({args.gp} 2024 - {args.driver}).\n")

    # Fit mechanical gear ratios once from the session (8 floats total, fixed per car/season)
    gear_ratios = fit_gear_ratios(test_windows)
    print("Fitted gear ratios (RPM / km/h):", {g: round(float(gear_ratios[g]), 1) for g in range(1, 9)})

    rows = []
    rows.append(("DWT Baseline", eval_dwt(test_windows)))
    if Path("quantized_autoencoder.pth").exists() and Path("dataset_stats.npy").exists():
        rows.append(("CNN INT8 Baseline", eval_baseline_cnn(test_windows)))

    # Honest Hankel-basis ablation (shows why causal Hankel fails on full-window projection)
    rows.append(("Hankel K=24 + Events", eval_codec(test_windows, CodecConfig(basis="hankel", k_speed=24, k_rpm=24, k_throttle=24))))

    # DCT-II Rate-Distortion sweep
    for k in [12, 16, 24, 32]:
        rows.append((f"DCT K={k:2d} + Events", eval_codec(test_windows, CodecConfig(basis="dct", k_speed=k, k_rpm=k, k_throttle=k))))

    # User's high-accuracy manual setting without gear-ratio coding
    rows.append(("DCT (16,52,40) raw RPM", eval_codec(test_windows, CodecConfig(basis="dct", k_speed=16, k_rpm=52, k_throttle=40))))

    # Physics Gear-Ratio RPM residual + DCT / RLE Throttle
    rows.append(("GR+DCT (16,12,40)", eval_codec(test_windows, CodecConfig(basis="dct", k_speed=16, k_rpm=12, k_throttle=40, use_gear_ratio_rpm=True), gear_ratios)))
    rows.append(("GR+DCT (16,16,28)+r8", eval_codec(test_windows, CodecConfig(basis="dct", k_speed=16, k_rpm=16, k_throttle=28, throttle_top_r=8, use_gear_ratio_rpm=True), gear_ratios)))
    rows.append(("GR+DCT (16,16,32)+r8", eval_codec(test_windows, CodecConfig(basis="dct", k_speed=16, k_rpm=16, k_throttle=32, throttle_top_r=8, use_gear_ratio_rpm=True), gear_ratios)))
    rows.append(("GR+RLE2% (16,16,rle)", eval_codec(test_windows, CodecConfig(basis="dct", k_speed=16, k_rpm=16, throttle_mode="rle", throttle_q_step=2, use_gear_ratio_rpm=True), gear_ratios)))
    rows.append(("GR+RLE5% (16,12,rle)", eval_codec(test_windows, CodecConfig(basis="dct", k_speed=16, k_rpm=12, throttle_mode="rle", throttle_q_step=5, use_gear_ratio_rpm=True), gear_ratios)))

    print("=" * 116)
    print(f"RATE-DISTORTION COMPARISON ({args.gp} 2024 - {args.driver}, Original FP32 = 2560 B, INT8 = 640 B)")
    print("=" * 116)
    print(
        f"{'Codec':<24} | {'Bytes':>6} | {'Zlib B':>6} | {'CR(32)':>6} | {'CR(Z)':>6} | {'vsI8':>5} | "
        f"{'Spd':>6} | {'RPM':>6} | {'Thr':>6} | {'Brk':>6} | {'Gear':>6} | {'Enc ms':>6}"
    )
    print("-" * 116)
    for name, r in rows:
        enc_str = "   -  " if math.isnan(r["enc_ms"]) else f"{r['enc_ms']:6.3f}"
        print(
            f"{name:<24} | {r['raw_bytes']:6.1f} | {r['zlib_bytes']:6.1f} | "
            f"{r['raw_cr_fp32']:5.1f}x | {r['zlib_cr_fp32']:5.1f}x | {r['zlib_cr_int8']:4.1f}x | "
            f"{fmt_psnr(r['psnr']['Speed'])} | {fmt_psnr(r['psnr']['RPM'])} | "
            f"{fmt_psnr(r['psnr']['Throttle'])} | {fmt_psnr(r['psnr']['Brake'])} | "
            f"{fmt_psnr(r['psnr']['nGear'])} | {enc_str}"
        )
    print("=" * 116)
    print("* CR(32) = vs FP32 raw (2560 B) | CR(Z) = zlib vs FP32 | vsI8 = zlib vs INT8 raw (640 B)")
    print("* PSNR columns are in dB; 'inf' indicates exact lossless reconstruction on finite-MSE check.")


if __name__ == "__main__":
    main()
