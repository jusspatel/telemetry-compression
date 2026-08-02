import sys
import torch
import numpy as np
import math
from pathlib import Path
import torch.ao.quantization as quant

from src.ingestion import load_driver_telemetry
from src.preprocessing import preprocess_dataset
from src.wavelets import decompose_window, threshold_coefficients, reconstruct_window, compression_ratio
from src.model import TelemetryAutoencoder
from src.config import CHANNELS, WINDOW_SIZE
from src.normalisation import normalize_windows, denormalize_windows

LATENT_CHANNELS = 4

def calculate_psnr(original, reconstructed):
    psnr_scores = {}
    for i, ch in enumerate(CHANNELS):
        orig_ch = original[:, i]
        recon_ch = reconstructed[:, i]
        mse = np.mean((orig_ch - recon_ch) ** 2)
        if mse == 0:
            psnr_scores[ch] = float('inf')
            continue
        data_range = np.max(orig_ch) - np.min(orig_ch)
        if data_range == 0: data_range = 1.0
        psnr = 20 * math.log10(data_range) - 10 * math.log10(mse)
        psnr_scores[ch] = psnr
    return psnr_scores

def main():
    dataset = load_driver_telemetry(2024, 'Silverstone', 'R', 'SAI', min_samples=20)
    processed = preprocess_dataset(dataset)
    test_windows = []
    for p in processed: test_windows.extend(p['windows'])
    
    stats = np.load("dataset_stats.npy", allow_pickle=True).item()
    
    model = TelemetryAutoencoder(latent_channels=LATENT_CHANNELS)
    model.eval()
    model.encoder.qconfig = quant.get_default_qat_qconfig('fbgemm')
    model.fuse_model(is_qat=False)
    quant.prepare(model.encoder, inplace=True)
    quant.convert(model.encoder, inplace=True)
    model.load_state_dict(torch.load("quantized_autoencoder.pth"))

    dwt_psnrs = {ch: [] for ch in CHANNELS}
    cnn_psnrs = {ch: [] for ch in CHANNELS}
    dwt_crs = []

    bottleneck_bytes = LATENT_CHANNELS * WINDOW_SIZE * 1 
    quant_metadata_bytes = 8
    original_bytes = WINDOW_SIZE * len(CHANNELS) * 4
    cnn_cr = original_bytes / (bottleneck_bytes + quant_metadata_bytes)

    zlib_sizes = []
    import zlib

    for w in test_windows:
        coeffs_dwt = decompose_window(w)
        thresh_dwt = threshold_coefficients(coeffs_dwt)
        recon_dwt = reconstruct_window(thresh_dwt, WINDOW_SIZE)
        
        throttle_idx = CHANNELS.index("Throttle")
        brake_idx = CHANNELS.index("Brake")
        ngear_idx = CHANNELS.index("nGear")
        
        recon_dwt[:, ngear_idx] = np.round(recon_dwt[:, ngear_idx])
        recon_dwt[:, throttle_idx] = np.clip(recon_dwt[:, throttle_idx], 0.0, 100.0)
        recon_dwt[:, brake_idx] = np.clip(recon_dwt[:, brake_idx], 0.0, 1.0)
        
        cr_dwt = compression_ratio(thresh_dwt)
        if cr_dwt != float('inf'): dwt_crs.append(cr_dwt)
        
        psnr_dwt = calculate_psnr(w, recon_dwt)
        for ch in CHANNELS: dwt_psnrs[ch].append(psnr_dwt[ch])

        w_norm = normalize_windows(np.expand_dims(w, 0), stats)[0]
        tensor = torch.tensor(w_norm.transpose(1, 0)).unsqueeze(0).float()

        with torch.no_grad():
            # Intercept latent representations to simulate entropy coding
            latent_float = model.encoder(tensor)
            out_tensor = model.decoder(latent_float)

        # QAT restricts latent_float to 8-bit equivalent ranges, so casting to uint8 accurately simulates disk size
        l_min, l_max = latent_float.min(), latent_float.max()
        if l_max > l_min:
            latent_uint8 = ((latent_float - l_min) / (l_max - l_min) * 255).round().byte().numpy()
        else:
            latent_uint8 = torch.zeros_like(latent_float).byte().numpy()
            
        compressed_bytes = len(zlib.compress(latent_uint8.tobytes()))
        zlib_sizes.append(compressed_bytes + quant_metadata_bytes)

        recon_cnn_norm = out_tensor.squeeze(0).numpy().transpose(1, 0)
        recon_cnn = denormalize_windows(np.expand_dims(recon_cnn_norm, 0), stats)[0]
        recon_cnn[:, ngear_idx] = np.round(recon_cnn[:, ngear_idx])
        recon_cnn[:, throttle_idx] = np.clip(recon_cnn[:, throttle_idx], 0.0, 100.0)
        recon_cnn[:, brake_idx] = np.clip(recon_cnn[:, brake_idx], 0.0, 1.0)

        psnr_cnn = calculate_psnr(w, recon_cnn)
        for ch in CHANNELS: cnn_psnrs[ch].append(psnr_cnn[ch])

    avg_dwt_cr = np.mean(dwt_crs)
    avg_zlib_cr = original_bytes / np.mean(zlib_sizes)
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS: DWT Baseline vs Channel-Bottleneck CNN")
    print("=" * 60)
    print(f"{'Metric':<20} | {'DWT Baseline':<15} | {'Quantized CNN'}")
    print("-" * 60)
    print(f"{'Raw Comp. Ratio':<20} | {avg_dwt_cr:>14.2f}x | {cnn_cr:>12.2f}x")
    print(f"{'+ Zlib Entropy CR':<20} | {'-':>15} | {avg_zlib_cr:>12.2f}x")
    print("-" * 60)
    for ch in CHANNELS:
        d_avg = np.mean([v for v in dwt_psnrs[ch] if v != float('inf')])
        m_avg = np.mean([v for v in cnn_psnrs[ch] if v != float('inf')])
        print(f"PSNR - {ch:<13} | {d_avg:>11.2f} dB | {m_avg:>10.2f} dB")
    print("=" * 60)

if __name__ == "__main__":
    main()
