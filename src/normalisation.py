import numpy as np
from pathlib import Path
import sys
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))
from src.config import CHANNELS
def compute_dataset_stats(window_list):
    """
    Compute channel-wise mean and std using ONLY training windows.
    """

    # Stack if it's a list, or just use as is if it's already a 3D array
    if isinstance(window_list, list):
        all_windows = np.stack(window_list, axis=0)
    else:
        all_windows = window_list

    stats = {}

    for i, channel in enumerate(CHANNELS):

        values = all_windows[:, :, i]

        stats[channel] = {

            "mean": values.mean(),

            "std": values.std()

        }

    return stats


def normalize_windows(windows, stats):
    windows = windows.copy()

    for i, channel in enumerate(CHANNELS):

        mean = stats[channel]["mean"]
        std = stats[channel]["std"]
        windows[:, :, i] = (windows[:, :, i] - mean) / (std + 1e-8)
    return windows


def denormalize_windows(windows, stats):
    """
    Reverse the normalization process to recover the original scale.
    """
    windows = windows.copy()

    for i, channel in enumerate(CHANNELS):
        mean = stats[channel]["mean"]
        std = stats[channel]["std"]
        windows[:, :, i] = (windows[:, :, i] * (std + 1e-8)) + mean

    return windows