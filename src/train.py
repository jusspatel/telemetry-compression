import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
import torch.ao.quantization as quant

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from src.ingestion import load_driver_telemetry
from src.preprocessing import preprocess_dataset
from src.model import TelemetryAutoencoder
from src.config import CHANNELS, WINDOW_SIZE
from src.normalisation import compute_dataset_stats, normalize_windows

LATENT_CHANNELS = 4

class TelemetryDataset(Dataset):
    def __init__(self, windows, stats):
        self.data = []
        for w in windows:
            w_norm = normalize_windows(np.expand_dims(w, 0), stats)[0]
            w_norm = w_norm.transpose(1, 0)
            self.data.append(torch.tensor(w_norm).float())
    def __len__(self): return len(self.data)
    def __getitem__(self, idx): return self.data[idx], self.data[idx]

def train():
    device = torch.device("cpu")
    print("Loading Telemetry...")
    sessions = [
        (2024, 'Monaco', 'R', 'LEC'),
        (2024, 'Monza', 'R', 'LEC'),
        (2024, 'Spa-Francorchamps', 'R', 'LEC'),
        (2024, 'Silverstone', 'R', 'LEC'),
    ]
    all_processed = []
    for year, gp, session, driver in sessions:
        try:
            ds = load_driver_telemetry(year, gp, session, driver, min_samples=20)
            if ds: all_processed.extend(preprocess_dataset(ds))
        except Exception: pass

    all_windows = []
    for p in all_processed: all_windows.extend(p['windows'])

    np.random.seed(42)
    indices = np.random.permutation(len(all_windows))
    split_idx = int(len(all_windows) * 0.8)
    train_windows = [all_windows[i] for i in indices[:split_idx]]
    val_windows = [all_windows[i] for i in indices[split_idx:]]

    stats = compute_dataset_stats(train_windows)
    np.save("dataset_stats.npy", stats)

    train_loader = DataLoader(TelemetryDataset(train_windows, stats), batch_size=64, shuffle=True)
    val_loader = DataLoader(TelemetryDataset(val_windows, stats), batch_size=64, shuffle=False)

    model = TelemetryAutoencoder(latent_channels=LATENT_CHANNELS).to(device)
    model.train()
    
    # Setup QAT
    model.encoder.qconfig = quant.get_default_qat_qconfig('fbgemm')
    model.fuse_model(is_qat=True)
    quant.prepare_qat(model.encoder, inplace=True)
    
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
    
    channel_weights = torch.tensor([1.0, 3.0, 1.0, 3.0, 2.0]).to(device).view(1, 5, 1)

    def custom_loss(outputs, targets):
        l1_errors = torch.abs(outputs - targets) * channel_weights
        
        diff_outputs = outputs[:, :, 1:] - outputs[:, :, :-1]
        diff_targets = targets[:, :, 1:] - targets[:, :, :-1]
        grad_errors = torch.abs(diff_outputs - diff_targets) * channel_weights
        
        fft_out = torch.fft.rfft(outputs, dim=-1)
        fft_tgt = torch.fft.rfft(targets, dim=-1)
        spectral_errors = torch.abs(torch.abs(fft_out) - torch.abs(fft_tgt)) * channel_weights
        
        loss = torch.mean(l1_errors) + torch.mean(grad_errors) * 10.0 + torch.mean(spectral_errors) * 0.5
        return loss

    epochs = 200
    print(f"\nStarting Channel-Bottleneck QAT Training (epochs={epochs})...")
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for inputs, targets in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = custom_loss(outputs, targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * inputs.size(0)

        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, targets in val_loader:
                outputs = model(inputs)
                loss = custom_loss(outputs, targets)
                val_loss += loss.item() * inputs.size(0)
        val_loss /= len(val_loader.dataset)
        scheduler.step(val_loss)
        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

    print("Quantizing Model...")
    model.eval()
    model.to('cpu')
    quant.convert(model.encoder, inplace=True)
    torch.save(model.state_dict(), "quantized_autoencoder.pth")
    print("Saved QAT model to quantized_autoencoder.pth")

if __name__ == "__main__":
    train()
