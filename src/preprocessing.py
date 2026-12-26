import numpy as np
import pandas as pd

from scipy.interpolate import interp1d
from typing import List, Dict
from pathlib import Path
import sys
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))
from src.config import (
    CHANNELS,
    RESAMPLE_FREQ_HZ,
    WINDOW_SIZE,
    STEP_SIZE,
)


# --------------------------------------------------------
# Step 1 : Uniform Resampling
# --------------------------------------------------------

def resample_lap(lap_df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert irregular FastF1 telemetry into a uniformly sampled signal.
    """

    time_sec = lap_df["Time"].dt.total_seconds().to_numpy()

    grid_start = np.ceil(time_sec[0] * RESAMPLE_FREQ_HZ) / RESAMPLE_FREQ_HZ
    grid_end = np.floor(time_sec[-1] * RESAMPLE_FREQ_HZ) / RESAMPLE_FREQ_HZ

    uniform_time = np.arange(
        grid_start,
        grid_end,
        1.0 / RESAMPLE_FREQ_HZ
    )

    resampled = {
        "Time_Sec": uniform_time
    }

    for channel in CHANNELS:

        interp_kind = "nearest" if channel in ("Brake", "nGear") else "linear"

        interpolator = interp1d(
            time_sec,
            lap_df[channel],
            kind=interp_kind,
            bounds_error=False,
            fill_value="extrapolate"
        )

        resampled[channel] = interpolator(uniform_time)

    return pd.DataFrame(resampled)

# --------------------------------------------------------
# Step 3 : Sliding Windows
# --------------------------------------------------------

def create_windows(df: pd.DataFrame):
    """
    Create fixed-length windows.

    Returns
    -------
    numpy array

    Shape:
        (num_windows, WINDOW_SIZE, num_channels)
    """

    signals = df[CHANNELS].to_numpy()

    windows = []

    for start in range(
        0,
        len(signals) - WINDOW_SIZE + 1,
        STEP_SIZE
    ):

        end = start + WINDOW_SIZE

        windows.append(signals[start:end])

    return np.asarray(windows)


# --------------------------------------------------------
# Full Pipeline
# --------------------------------------------------------

def preprocess_dataset(dataset: List[Dict]):
    """
    Process every lap.

    Input:
        list of dictionaries from ingestion.py

    Output:
        list of dictionaries
    """

    processed = []

    for sample in dataset:

        telemetry = sample["telemetry"]
        telemetry = resample_lap(telemetry)
        windows = create_windows(telemetry)
        processed.append({

            "metadata": sample["metadata"],

            "windows": windows
        })
    return processed