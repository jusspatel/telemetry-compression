import sys
import torch
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

project_root = Path(__file__).resolve().parent
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from src.ingestion import load_driver_telemetry
from src.preprocessing import preprocess_dataset
from src.wavelets import decompose_window, threshold_coefficients, reconstruct_window, compression_ratio
from src.config import CHANNELS, WINDOW_SIZE
from src.model import TelemetryAutoencoder
from src.normalisation import normalize_windows, denormalize_windows

LATENT_CHANNELS = 4

def visualize():
    dataset = load_driver_telemetry(2024, 'Silverstone', 'R', 'SAI', min_samples=20)
    if not dataset:
        return
    processed = preprocess_dataset(dataset)
    laps_data = processed[0]['windows']

    throttle_idx = CHANNELS.index("Throttle")
    brake_idx = CHANNELS.index("Brake")
    scores = [np.var(w[:, throttle_idx]) + np.var(w[:, brake_idx]) for w in laps_data]
    best_window_idx = np.argmax(scores)
    window = laps_data[best_window_idx]

    coeffs = decompose_window(window)
    thresh_coeffs = threshold_coefficients(coeffs)
    cr_dwt = compression_ratio(thresh_coeffs)
    reconstructed_dwt = reconstruct_window(thresh_coeffs, WINDOW_SIZE)

    throttle_idx = CHANNELS.index("Throttle")
    brake_idx = CHANNELS.index("Brake")
    ngear_idx = CHANNELS.index("nGear")
    
    reconstructed_dwt[:, ngear_idx] = np.round(reconstructed_dwt[:, ngear_idx])
    reconstructed_dwt[:, throttle_idx] = np.clip(reconstructed_dwt[:, throttle_idx], 0.0, 100.0)
    reconstructed_dwt[:, brake_idx] = np.clip(reconstructed_dwt[:, brake_idx], 0.0, 1.0)

    stats = np.load("dataset_stats.npy", allow_pickle=True).item()

    model = TelemetryAutoencoder(latent_channels=LATENT_CHANNELS)
    import torch.ao.quantization as quant
    model.eval()
    model.encoder.qconfig = quant.get_default_qat_qconfig('fbgemm')
    model.fuse_model(is_qat=False)
    quant.prepare(model.encoder, inplace=True)
    quant.convert(model.encoder, inplace=True)
    model.load_state_dict(torch.load("quantized_autoencoder.pth"))

    w_norm = normalize_windows(np.expand_dims(window, 0), stats)[0]
    tensor = torch.tensor(w_norm.transpose(1, 0)).unsqueeze(0).float()

    with torch.no_grad():
        out_tensor = model(tensor)

    recon_cnn_norm = out_tensor.squeeze(0).numpy().transpose(1, 0)
    reconstructed_cnn = denormalize_windows(np.expand_dims(recon_cnn_norm, 0), stats)[0]
    
    reconstructed_cnn[:, ngear_idx] = np.round(reconstructed_cnn[:, ngear_idx])
    reconstructed_cnn[:, throttle_idx] = np.clip(reconstructed_cnn[:, throttle_idx], 0.0, 100.0)
    reconstructed_cnn[:, brake_idx] = np.clip(reconstructed_cnn[:, brake_idx], 0.0, 1.0)

    original_bytes = WINDOW_SIZE * len(CHANNELS) * 4
    # Time dimension is not downsampled: 128 timesteps
    bottleneck_bytes = LATENT_CHANNELS * WINDOW_SIZE * 1 
    quant_metadata_bytes = 8
    cnn_cr = original_bytes / (bottleneck_bytes + quant_metadata_bytes)

    fig, axes = plt.subplots(len(CHANNELS), 1, figsize=(12, 14), sharex=True)
    time_axis = np.arange(WINDOW_SIZE) / 5.0

    for i, channel in enumerate(CHANNELS):
        axes[i].plot(time_axis, window[:, i], label="Original", color="black", alpha=0.9, lw=2)
        axes[i].plot(time_axis, reconstructed_dwt[:, i], label=f"DWT ({cr_dwt:.1f}x)", color="orange", alpha=0.8, lw=2, linestyle='--')
        axes[i].plot(time_axis, reconstructed_cnn[:, i], label=f"CNN ({cnn_cr:.1f}x)", color="blue", alpha=0.8, lw=2, linestyle='-.')
        axes[i].set_ylabel(channel)
        axes[i].legend(loc="upper right")
        axes[i].grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time (seconds)")
    fig.suptitle("Compression Visualizer: Original vs DWT vs Channel-Bottleneck CNN", fontsize=16)
    plt.tight_layout()
    plt.savefig("cnn_comparison_viz.png", dpi=150)
    print(f"Saved visualization to cnn_comparison_viz.png")

if __name__ == "__main__":
    visualize()
