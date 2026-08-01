import sys
import torch
import torch.ao.quantization as quant
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# ensure src is in path
project_root = Path(__file__).resolve().parent
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from src.ingestion import load_driver_telemetry
from src.preprocessing import preprocess_dataset
from src.wavelets import (
    decompose_window, threshold_coefficients, reconstruct_window,
    compression_ratio
)
from src.config import CHANNELS, WINDOW_SIZE
from src.model import TelemetryAutoencoder
from src.normalisation import normalize_windows, denormalize_windows

LATENT_CHANNELS = 20


def visualize():
    # 1. Load telemetry
    dataset = load_driver_telemetry(2024, 'Silverstone', 'R', 'SAI', min_samples=20)

    if not dataset:
        print("Failed to load telemetry.")
        return

    processed = preprocess_dataset(dataset)
    laps_data = processed[0]['windows']

    # 2. Find an interesting window (high variance in throttle + brake)
    throttle_idx = CHANNELS.index("Throttle")
    brake_idx = CHANNELS.index("Brake")
    scores = [np.var(w[:, throttle_idx]) + np.var(w[:, brake_idx]) for w in laps_data]
    best_window_idx = np.argmax(scores)
    window = laps_data[best_window_idx]

    # 3. DWT BASELINE
    coeffs = decompose_window(window)
    thresh_coeffs = threshold_coefficients(coeffs)
    reconstructed_dwt = reconstruct_window(thresh_coeffs, WINDOW_SIZE)
    cr_dwt = compression_ratio(thresh_coeffs)

    # 4. QUANTIZED CNN
    stats = np.load("dataset_stats.npy", allow_pickle=True).item()

    model = TelemetryAutoencoder(latent_channels=LATENT_CHANNELS)
    model.encoder.qconfig = quant.get_default_qat_qconfig('x86')
    model.decoder.qconfig = None
    model.eval()
    model.fuse_model()
    model = quant.prepare(model, inplace=True)
    model = quant.convert(model, inplace=True)
    model.load_state_dict(torch.load("quantized_autoencoder.pth"))

    w_norm = normalize_windows(np.expand_dims(window, 0), stats)[0]
    tensor = torch.tensor(w_norm.transpose(1, 0)).unsqueeze(0).float()

    with torch.no_grad():
        out_tensor = model(tensor)

    recon_cnn_norm = out_tensor.squeeze(0).numpy().transpose(1, 0)
    reconstructed_cnn = denormalize_windows(np.expand_dims(recon_cnn_norm, 0), stats)[0]
    
    # Round nGear (Channel 4) to nearest integer
    ngear_idx = CHANNELS.index("nGear")
    reconstructed_cnn[:, ngear_idx] = np.round(reconstructed_cnn[:, ngear_idx])

    # Honest CR
    original_bytes = WINDOW_SIZE * len(CHANNELS) * 4
    cnn_cr = original_bytes / (LATENT_CHANNELS * 32 + 8)

    # 5. Plot
    fig, axes = plt.subplots(len(CHANNELS), 1, figsize=(12, 14), sharex=True)
    time_axis = np.arange(WINDOW_SIZE) / 5.0

    for i, channel in enumerate(CHANNELS):
        axes[i].plot(time_axis, window[:, i], label="Original", color="black", alpha=0.9, lw=2)
        axes[i].plot(time_axis, reconstructed_dwt[:, i], label=f"DWT ({cr_dwt:.1f}x)",
                     color="orange", alpha=0.8, lw=2, linestyle='--')
        axes[i].plot(time_axis, reconstructed_cnn[:, i], label=f"CNN ({cnn_cr:.1f}x)",
                     color="blue", alpha=0.8, lw=2, linestyle='-.')

        axes[i].set_ylabel(channel)
        axes[i].legend(loc="upper right")
        axes[i].grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time (seconds)")
    fig.suptitle(f"Compression Visualizer: Original vs DWT vs Quantized CNN", fontsize=16)

    plt.tight_layout()
    artifact_path = Path(r"cnn_comparison_viz.png")
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(artifact_path, dpi=150)
    print(f"Saved visualization to {artifact_path}")

if __name__ == "__main__":
    visualize()
