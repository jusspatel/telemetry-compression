CHANNELS = [
    "Speed",
    "RPM",
    "Throttle",
    "Brake",
    "nGear"
]

RAW_FREQ_ESTIMATE = 3.8      # Informational
RESAMPLE_FREQ_HZ = 5         # Actual preprocessing frequency
WINDOW_SIZE = 128
STEP_SIZE = 128

WAVELET = "haar"
DWT_LEVEL = 3
THRESHOLD_METHOD = "hard"      # "hard" or "soft"
THRESHOLD_VALUE = 0.05
from pathlib import Path
DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok="True")
