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
from src.stu_model import TelemetryHybridAutoencoder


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


def load_quantized_baseline(path: str, latent_channels: int = 4):
    model = TelemetryAutoencoder(latent_channels=latent_channels)
    model.eval()
    model.encoder.qconfig = quant.get_default_qat_qconfig("fbgemm")
    model.fuse_model(is_qat=False)
    quant.prepare(model.encoder, inplace=True)
    quant.convert(model.encoder, inplace=True)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=False))
    return model


def load_quantized_hybrid(path: str):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "state_dict" in ckpt and "config" in ckpt:
        cfg = ckpt["config"]
        state_dict = ckpt["state_dict"]
    else:
        raise ValueError("Expected hybrid checkpoint dict with 'state_dict' and 'config'.")

    model = TelemetryHybridAutoencoder(**cfg)
    model.eval()
    model.encoder.qconfig = quant.get_default_qat_qconfig("fbgemm")
    model.fuse_model(is_qat=False)
    quant.prepare(model.encoder, inplace=True)
    quant.convert(model.encoder, inplace=True)
    model.load_state_dict(state_dict)
    return model, cfg


def evaluate_model(model, test_windows, stats, latent_channels: int = 4, latency_runs: int = 500):
    throttle_idx = CHANNELS.index("Throttle")
    brake_idx = CHANNELS.index("Brake")
    ngear_idx = CHANNELS.index("nGear")
    speed_idx = CHANNELS.index("Speed")

    original_bytes = WINDOW_SIZE * len(CHANNELS) * 4
    bottleneck_bytes = latent_channels * WINDOW_SIZE * 1
    quant_metadata_bytes = 8
    raw_cr = original_bytes / (bottleneck_bytes + quant_metadata_bytes)

    psnrs = {ch: [] for ch in CHANNELS}
    maes = {ch: [] for ch in CHANNELS}
    corrs = {ch: [] for ch in CHANNELS}
    zlib_sizes = []
    transient_abs_err = []
    steady_abs_err = []

    for w in test_windows:
        w_norm = normalize_windows(np.expand_dims(w, 0), stats)[0]
        tensor = torch.tensor(w_norm.transpose(1, 0)).unsqueeze(0).float()

        with torch.no_grad():
            latent_float = model.encoder(tensor)
            out_tensor = model.decoder(latent_float)

        l_min, l_max = latent_float.min(), latent_float.max()
        if l_max > l_min:
            latent_uint8 = ((latent_float - l_min) / (l_max - l_min) * 255).round().byte().numpy()
        else:
            latent_uint8 = torch.zeros_like(latent_float).byte().numpy()
        zlib_sizes.append(len(zlib.compress(latent_uint8.tobytes())) + quant_metadata_bytes)

        recon_norm = out_tensor.squeeze(0).numpy().transpose(1, 0)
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

        # Transient mask: brake transition, gear change, or sharp speed drop (>5 km/h per 0.2s sample)
        brake_edge = np.zeros(WINDOW_SIZE, dtype=bool)
        gear_edge = np.zeros(WINDOW_SIZE, dtype=bool)
        speed_edge = np.zeros(WINDOW_SIZE, dtype=bool)
        brake_edge[1:] = np.abs(np.diff(w[:, brake_idx])) > 0.5
        gear_edge[1:] = np.abs(np.diff(w[:, ngear_idx])) > 0.5
        speed_edge[1:] = np.abs(np.diff(w[:, speed_idx])) > 5.0
        t_mask = brake_edge | gear_edge | speed_edge

        speed_err = np.abs(w[:, speed_idx] - recon[:, speed_idx])
        if np.any(t_mask):
            transient_abs_err.append(np.mean(speed_err[t_mask]))
        if np.any(~t_mask):
            steady_abs_err.append(np.mean(speed_err[~t_mask]))

    # Latency benchmark (encoder-only + full autoencoder)
    dummy = torch.randn(1, len(CHANNELS), WINDOW_SIZE)
    for _ in range(30):
        _ = model(dummy)

    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(latency_runs):
            _ = model.encoder(dummy)
    enc_ms = ((time.perf_counter() - t0) / latency_runs) * 1000.0

    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(latency_runs):
            _ = model(dummy)
    full_ms = ((time.perf_counter() - t0) / latency_runs) * 1000.0

    return {
        "raw_cr": raw_cr,
        "zlib_cr": original_bytes / float(np.mean(zlib_sizes)),
        "psnr": {ch: float(np.mean([v for v in psnrs[ch] if v != float("inf")])) for ch in CHANNELS},
        "mae": {ch: float(np.mean(maes[ch])) for ch in CHANNELS},
        "corr": {ch: float(np.mean(corrs[ch])) for ch in CHANNELS},
        "speed_transient_mae": float(np.mean(transient_abs_err)) if transient_abs_err else float("nan"),
        "speed_steady_mae": float(np.mean(steady_abs_err)) if steady_abs_err else float("nan"),
        "enc_ms": enc_ms,
        "full_ms": full_ms,
    }


def main():
    parser = argparse.ArgumentParser(description="Compare Baseline CNN vs Hybrid STU Encoder")
    parser.add_argument("--baseline", type=str, default="quantized_autoencoder.pth")
    parser.add_argument("--hybrid", type=str, default="quantized_hybrid_autoencoder.pth")
    parser.add_argument("--gp", type=str, default="Silverstone")
    parser.add_argument("--driver", type=str, default="SAI")
    args = parser.parse_args()

    dataset = load_driver_telemetry(2024, args.gp, "R", args.driver, min_samples=20)
    processed = preprocess_dataset(dataset)
    test_windows = []
    for p in processed:
        test_windows.extend(p["windows"])
    print(f"Loaded {len(test_windows)} test windows ({args.gp} - {args.driver}).")

    stats = np.load("dataset_stats.npy", allow_pickle=True).item()

    base_model = load_quantized_baseline(args.baseline)
    base_res = evaluate_model(base_model, test_windows, stats)

    if not Path(args.hybrid).exists():
        print(f"\nHybrid checkpoint '{args.hybrid}' not found. Run: python src/train_hybrid.py")
        return

    hyb_model, cfg = load_quantized_hybrid(args.hybrid)
    hyb_res = evaluate_model(hyb_model, test_windows, stats, latent_channels=cfg["latent_channels"])

    print("\n" + "=" * 72)
    print(f"BASELINE CNN vs HYBRID STU ENCODER ({args.gp} 2024 - {args.driver})")
    print(f"Hybrid Config: {cfg}")
    print("=" * 72)
    print(f"{'Metric':<26} | {'Baseline CNN':>18} | {'Hybrid STU':>18}")
    print("-" * 72)
    print(f"{'Raw Comp. Ratio':<26} | {base_res['raw_cr']:>17.2f}x | {hyb_res['raw_cr']:>17.2f}x")
    print(f"{'+ Zlib Entropy CR':<26} | {base_res['zlib_cr']:>17.2f}x | {hyb_res['zlib_cr']:>17.2f}x")
    print(f"{'Encoder Latency (INT8)':<26} | {base_res['enc_ms']:>15.3f} ms | {hyb_res['enc_ms']:>15.3f} ms")
    print(f"{'Full AE Latency':<26} | {base_res['full_ms']:>15.3f} ms | {hyb_res['full_ms']:>15.3f} ms")
    print(f"{'Speed MAE (Steady)':<26} | {base_res['speed_steady_mae']:>18.4f} | {hyb_res['speed_steady_mae']:>18.4f}")
    print(f"{'Speed MAE (Transient)':<26} | {base_res['speed_transient_mae']:>18.4f} | {hyb_res['speed_transient_mae']:>18.4f}")
    print("-" * 72)
    for ch in CHANNELS:
        print(f"PSNR - {ch:<19} | {base_res['psnr'][ch]:>15.2f} dB | {hyb_res['psnr'][ch]:>15.2f} dB")
    print("-" * 72)
    for ch in CHANNELS:
        print(f"MAE  - {ch:<19} | {base_res['mae'][ch]:>18.4f} | {hyb_res['mae'][ch]:>18.4f}")
    print("-" * 72)
    for ch in CHANNELS:
        print(f"Corr - {ch:<19} | {base_res['corr'][ch]:>18.4f} | {hyb_res['corr'][ch]:>18.4f}")
    print("=" * 72)


if __name__ == "__main__":
    main()
