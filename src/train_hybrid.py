import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.ao.quantization as quant
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from src.config import WINDOW_SIZE
from src.ingestion import load_driver_telemetry
from src.model import TelemetryAutoencoder
from src.normalisation import compute_dataset_stats, normalize_windows
from src.preprocessing import preprocess_dataset
from src.stu_model import TelemetryHybridAutoencoder


class TelemetryDataset(Dataset):
    def __init__(self, windows, stats):
        self.data = []
        for w in windows:
            w_norm = normalize_windows(np.expand_dims(w, 0), stats)[0]
            w_norm = w_norm.transpose(1, 0)
            self.data.append(torch.tensor(w_norm).float())

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.data[idx]


def count_params(module):
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in module.parameters() if not p.requires_grad)
    return trainable, frozen


def train(args):
    device = torch.device("cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print("Loading Telemetry...")
    sessions = [
        (2024, "Monaco", "R", "LEC"),
        (2024, "Monza", "R", "LEC"),
        (2024, "Spa", "R", "LEC"),
        (2024, "Silverstone", "R", "LEC"),
    ]
    all_processed = []
    for year, gp, session, driver in sessions:
        try:
            ds = load_driver_telemetry(year, gp, session, driver, min_samples=20)
            if ds:
                all_processed.extend(preprocess_dataset(ds))
                print(f"Loaded {year} {gp} ({session}) - {driver}")
        except Exception as e:
            print(f"Skipped {year} {gp} ({session}) - {driver}: {e}")

    all_windows = []
    for p in all_processed:
        all_windows.extend(p["windows"])

    if not all_windows:
        raise RuntimeError("No telemetry windows loaded. Check data/ cache.")

    indices = np.random.permutation(len(all_windows))
    split_idx = int(len(all_windows) * 0.8)
    train_windows = [all_windows[i] for i in indices[:split_idx]]
    val_windows = [all_windows[i] for i in indices[split_idx:]]
    print(f"Dataset split: {len(train_windows)} train / {len(val_windows)} val windows")

    stats_path = Path("dataset_stats.npy")
    if stats_path.exists():
        stats = np.load(stats_path, allow_pickle=True).item()
        print("Reusing existing dataset_stats.npy (keeps baseline untouched).")
    else:
        stats = compute_dataset_stats(train_windows)
        np.save(stats_path, stats)
        print("Computed and saved dataset_stats.npy.")

    train_loader = DataLoader(TelemetryDataset(train_windows, stats), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(TelemetryDataset(val_windows, stats), batch_size=args.batch_size, shuffle=False)

    # Compare encoder parameter counts against baseline CNN
    base_enc = TelemetryAutoencoder(latent_channels=args.latent_channels).encoder
    base_t, base_f = count_params(base_enc)

    model = TelemetryHybridAutoencoder(
        latent_channels=args.latent_channels,
        seq_len=WINDOW_SIZE,
        num_filters=args.num_filters,
        stu_hidden_dim=args.hidden_dim if args.hidden_dim > 0 else None,
        causal=not args.non_causal,
        use_neg_branch=args.use_neg_branch,
    ).to(device)
    hyb_t, hyb_f = count_params(model.encoder)

    print("-" * 60)
    print(f"Baseline CNN Encoder : {base_t:,} trainable | {base_f:,} frozen")
    print(
        f"Hybrid STU Encoder   : {hyb_t:,} trainable | {hyb_f:,} frozen "
        f"(K={args.num_filters}, hidden={args.hidden_dim}, causal={not args.non_causal}, neg={args.use_neg_branch})"
    )
    print(f"Trainable reduction  : {(1.0 - hyb_t / base_t) * 100:.1f}%")
    print("-" * 60)

    # Setup QAT on encoder only (matches src/train.py)
    model.train()
    model.encoder.qconfig = quant.get_default_qat_qconfig("fbgemm")
    model.fuse_model(is_qat=True)
    quant.prepare_qat(model.encoder, inplace=True)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.Adam(trainable_params, lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)

    weights = [float(x) for x in args.channel_weights.split(",")]
    if len(weights) != 5:
        raise ValueError(f"--channel-weights must have 5 comma-separated floats, got {args.channel_weights}")
    channel_weights = torch.tensor(weights).to(device).view(1, 5, 1)
    print(f"Channel weights      : {weights}")

    def custom_loss(outputs, targets):
        l1_errors = torch.abs(outputs - targets) * channel_weights

        diff_outputs = outputs[:, :, 1:] - outputs[:, :, :-1]
        diff_targets = targets[:, :, 1:] - targets[:, :, :-1]
        grad_errors = torch.abs(diff_outputs - diff_targets) * channel_weights

        fft_out = torch.fft.rfft(outputs, dim=-1)
        fft_tgt = torch.fft.rfft(targets, dim=-1)
        spectral_errors = torch.abs(torch.abs(fft_out) - torch.abs(fft_tgt)) * channel_weights

        return torch.mean(l1_errors) + torch.mean(grad_errors) * 10.0 + torch.mean(spectral_errors) * 0.5

    print(f"\nStarting Hybrid STU QAT Training (epochs={args.epochs})...")
    best_val = float("inf")
    best_state = None

    for epoch in range(args.epochs):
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

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if (epoch + 1) % 10 == 0 or epoch == 0 or (epoch + 1) == args.epochs:
            print(f"Epoch {epoch+1:>3}/{args.epochs} | Train: {train_loss:.4f} | Val: {val_loss:.4f} | Best: {best_val:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)

    print("\nQuantizing Hybrid Encoder to INT8 (fbgemm)...")
    model.eval()
    model.to("cpu")
    quant.convert(model.encoder, inplace=True)

    checkpoint = {
        "state_dict": model.state_dict(),
        "config": {
            "latent_channels": args.latent_channels,
            "seq_len": WINDOW_SIZE,
            "num_filters": args.num_filters,
            "stu_hidden_dim": args.hidden_dim if args.hidden_dim > 0 else None,
            "causal": not args.non_causal,
            "use_neg_branch": args.use_neg_branch,
        },
        "best_val_loss": best_val,
    }
    torch.save(checkpoint, args.out)
    print(f"Saved quantized Hybrid STU model to {args.out}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train QAT Hybrid STU Telemetry Autoencoder")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--latent-channels", type=int, default=4)
    parser.add_argument("--num-filters", type=int, default=12, help="Top-K Hankel spectral filters")
    parser.add_argument("--hidden-dim", type=int, default=16, help="STU 1x1 hidden dim (0 for pure linear mixing)")
    parser.add_argument("--non-causal", action="store_true", help="Use centered non-causal Hankel filtering")
    parser.add_argument("--use-neg-branch", action="store_true", help="Include alternating-sign negative eigenvalue branch")
    parser.add_argument("--channel-weights", type=str, default="1,3,1,3,2", help="Loss weights for Speed,RPM,Throttle,Brake,nGear")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="quantized_hybrid_autoencoder.pth")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
