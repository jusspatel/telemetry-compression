import sys
import torch
import torch.nn as nn
import torch.optim as optim
import torch.ao.quantization as quant
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path

# Ensure src is in path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from src.ingestion import load_driver_telemetry
from src.preprocessing import preprocess_dataset
from src.model import TelemetryAutoencoder, DWT_COEFF_DIM
from src.config import CHANNELS, WINDOW_SIZE
from src.normalisation import compute_dataset_stats, normalize_windows

# ==========================================
# 1. Dataset Preparation
# ==========================================
class TelemetryDataset(Dataset):
    """
    Each sample is a window of (channels, length).
    The CNN autoencoder learns to compress and reconstruct this window directly in the time domain.
    """

    def __init__(self, windows, stats):
        self.data = []

        for w in windows:
            # Normalize
            w_norm = normalize_windows(np.expand_dims(w, 0), stats)[0]
            # Transpose to (channels, sequence_length) -> (5, 128)
            w_norm = w_norm.transpose(1, 0)
            self.data.append(torch.tensor(w_norm).float())

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # Autoencoder: Input and Target are the same
        return self.data[idx], self.data[idx]


def get_dataloaders(batch_size=32):
    print("Loading Telemetry from multiple tracks for diversity...")
    
    sessions = [
        (2024, 'Monaco', 'R', 'LEC'),
        (2024, 'Monza', 'R', 'LEC'),
        (2024, 'Spa', 'R', 'LEC'),
        (2024, 'Silverstone', 'R', 'LEC'),
    ]
    
    all_processed = []
    for year, gp, session, driver in sessions:
        try:
            dataset = load_driver_telemetry(year, gp, session, driver, min_samples=20)
            if dataset:
                all_processed.extend(preprocess_dataset(dataset))
        except Exception as e:
            print(f"Warning: Could not load {gp}: {e}")

    if not all_processed:
        raise ValueError("Failed to load any telemetry datasets")

    all_windows = []
    for p in all_processed:
        all_windows.extend(p['windows'])
    
    print(f"Total windows collected: {len(all_windows)}")

    np.random.seed(42)
    indices = np.random.permutation(len(all_windows))
    split_idx = int(len(all_windows) * 0.8)
    train_windows = [all_windows[i] for i in indices[:split_idx]]
    val_windows = [all_windows[i] for i in indices[split_idx:]]

    stats = compute_dataset_stats(train_windows)
    np.save("dataset_stats.npy", stats)

    print(f"Train windows: {len(train_windows)} | Val windows: {len(val_windows)}")

    train_dataset = TelemetryDataset(train_windows, stats)
    val_dataset = TelemetryDataset(val_windows, stats)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader


# ==========================================
# 2. Training Loop
# ==========================================
LATENT_CHANNELS = 20

def train():
    device = torch.device("cpu")

    train_loader, val_loader = get_dataloaders(batch_size=64)

    model = TelemetryAutoencoder(latent_channels=LATENT_CHANNELS)
    model.train()

    # --- QAT SETUP ---
    model.encoder.qconfig = quant.get_default_qat_qconfig('x86')
    model.decoder.qconfig = None

    model.fuse_model(is_qat=True)
    model = quant.prepare_qat(model, inplace=True)

    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
    
    # Use L1 Loss (MAE) with channel weighting to preserve sharp edges and spikes.
    # Channels: 0:Speed, 1:RPM, 2:Throttle, 3:Brake, 4:nGear
    channel_weights = torch.tensor([1.0, 3.0, 1.0, 3.0, 2.0]).to(device)
    channel_weights = channel_weights.view(1, 5, 1)

    def custom_loss(outputs, targets):
        # L1 Error
        l1_errors = torch.abs(outputs - targets)
        weighted_errors = l1_errors * channel_weights
        
        # Temporal Gradient Error (Rate of change)
        diff_outputs = outputs[:, :, 1:] - outputs[:, :, :-1]
        diff_targets = targets[:, :, 1:] - targets[:, :, :-1]
        grad_errors = torch.abs(diff_outputs - diff_targets)
        weighted_grad = grad_errors * channel_weights
        
        # Spectral (FFT) Error
        # Extracts magnitude spectrum to force the network to output same frequency content
        fft_out = torch.fft.rfft(outputs, dim=-1)
        fft_tgt = torch.fft.rfft(targets, dim=-1)
        
        mag_out = torch.abs(fft_out)
        mag_tgt = torch.abs(fft_tgt)
        
        spectral_errors = torch.abs(mag_out - mag_tgt)
        weighted_spectral = spectral_errors * channel_weights
        
        # Combine: Base shape + Rate of Change + Frequency Texture
        loss = torch.mean(weighted_errors) + \
               torch.mean(weighted_grad) * 10.0 + \
               torch.mean(weighted_spectral) * 0.5
               
        return loss

    criterion = custom_loss

    epochs = 150

    print(f"\nStarting QAT Training (latent_channels={LATENT_CHANNELS}, epochs={epochs})...")
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0

        for inputs, targets in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * inputs.size(0)

        train_loss /= len(train_loader.dataset)

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, targets in val_loader:
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                val_loss += loss.item() * inputs.size(0)
        val_loss /= len(val_loader.dataset)

        scheduler.step(val_loss)

        print(f"Epoch {epoch+1}/{epochs} | Train MSE: {train_loss:.6f} | Val MSE: {val_loss:.6f}")

        # Freeze quantizer observers at 75% of training
        if epoch == int(epochs * 0.75):
            print(">>> Freezing quantization observers")
            model.apply(quant.disable_observer)

    print("Training Complete.")

    # Convert QAT model → fully quantized inference model
    model.eval()
    quantized_model = quant.convert(model, inplace=False)

    torch.save(quantized_model.state_dict(), "quantized_autoencoder.pth")
    print("Saved quantized model to quantized_autoencoder.pth")

if __name__ == "__main__":
    train()
