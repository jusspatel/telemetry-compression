import sys
import torch
import numpy as np
from pathlib import Path
import torch.ao.quantization as quant

from src.ingestion import load_driver_telemetry
from src.preprocessing import preprocess_dataset
from src.model import TelemetryAutoencoder
from src.config import CHANNELS, WINDOW_SIZE
from src.normalisation import normalize_windows, denormalize_windows

LATENT_CHANNELS = 4

def main():
    print("Loading Test Dataset...")
    dataset = load_driver_telemetry(2024, 'Silverstone', 'R', 'SAI', min_samples=20)
    if not dataset:
        print("Failed to load dataset.")
        return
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

    print("Analyzing Windows for Transients (Sharp Events)...")
    
    rpm_idx = CHANNELS.index("RPM")
    transient_scores = []
    for w in test_windows:
        rpm_data = w[:, rpm_idx]
        grad = np.max(np.abs(rpm_data[1:] - rpm_data[:-1]))
        transient_scores.append(grad)
        
    sorted_indices = np.argsort(transient_scores)
    n_windows = len(test_windows)
    
    steady_state_idx = sorted_indices[:int(n_windows * 0.2)]
    high_transient_idx = sorted_indices[-int(n_windows * 0.2):]
    
    def evaluate_subset(indices):
        maes = {ch: [] for ch in CHANNELS}
        for idx in indices:
            w = test_windows[idx]
            w_norm = normalize_windows(np.expand_dims(w, 0), stats)[0]
            tensor = torch.tensor(w_norm.transpose(1, 0)).unsqueeze(0).float()
            with torch.no_grad():
                out_tensor = model(tensor)
            recon_cnn_norm = out_tensor.squeeze(0).numpy().transpose(1, 0)
            recon_cnn = denormalize_windows(np.expand_dims(recon_cnn_norm, 0), stats)[0]
            
            throttle_idx = CHANNELS.index("Throttle")
            brake_idx = CHANNELS.index("Brake")
            ngear_idx = CHANNELS.index("nGear")
            
            recon_cnn[:, ngear_idx] = np.round(recon_cnn[:, ngear_idx])
            recon_cnn[:, throttle_idx] = np.clip(recon_cnn[:, throttle_idx], 0.0, 100.0)
            recon_cnn[:, brake_idx] = np.clip(recon_cnn[:, brake_idx], 0.0, 1.0)
            
            for i, ch in enumerate(CHANNELS):
                orig_ch = w[:, i]
                recon_ch = recon_cnn[:, i]
                mae = np.mean(np.abs(orig_ch - recon_ch))
                maes[ch].append(mae)
        return {ch: np.mean(maes[ch]) for ch in CHANNELS}

    steady_maes = evaluate_subset(steady_state_idx)
    transient_maes = evaluate_subset(high_transient_idx)
    
    print("TRANSIENT PRESERVATION ANALYSIS")
    print(f"{'Channel':<15} | {'Steady-State MAE':<20} | {'High-Transient MAE'}")
    
    for ch in CHANNELS:
        print(f"{ch:<15} | {steady_maes[ch]:>17.4f}    | {transient_maes[ch]:>17.4f}")
if __name__ == "__main__":
    main()
