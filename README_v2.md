# Telemetry Compressor v2 — 100 Hz Sim Edition (`GR-Delta1` + C99)

<<<<<<< Updated upstream
=======
> **Download standalone Windows CLI (`tv2.exe`):** [Latest GitHub Release](https://github.com/jusspatel/telemetry-compression/releases/latest) *(zero dependencies, ready to run)*  
>>>>>>> Stashed changes
> **Other versions:** [README.md](README.md) (5 Hz FastF1 Spectral + Event Codec) · [README_v1.md](README_v1.md) (Original INT8 QAT CNN Autoencoder)

High-rate **100 Hz** Assetto Corsa telemetry codec (**Zandvoort** & **Spa-Francorchamps**) engineered for **zero Gibbs ringing**, **hard-bounded RPM error (`MaxErr <= q/2`)**, **tiny memory footprint (`~569 B` model, `~3.2 KB` RAM)**, and **standalone zero-allocation C99 execution (`~40–55 µs`/window)**.

## Architecture (Per Channel Signal Class)

| Channel | Method | Guarantee |
|---|---|---|
| **Speed** | Banded `JPEG-DCT` + lossless `rANS` (`float16` DC/scales) | `0.095–0.127 km/h` MAE at `K=14` |
| **RPM** | **`GR-Delta1 (4ctx)`** closed-loop delta + causal `rANS` (uses decoded `Speed` rounded to `0.01 km/h` + lossless `nGear`, `D1` fallback on neutral/shifts) | **Zero ringing**, hard **`MaxErr <= q_step / 2`** (`±5`, `±10`, or `±40 RPM`) |
| **Throttle** | Exact `3-State` mask (`0%` / partial / `100%`) + direct `n`-bit partial | Zero ringing, dead-flat `0%`/`100%` (`~46.7–53.3 dB`) |
| **Brake** | Exact `3-State` mask + direct `n`-bit partial *(continuous trail-braking)* | Zero ringing, preserves trail-braking (`~46.1–52.2 dB` vs `20 dB` binary) |
| **nGear** | Exact `uint8` change-point events | **100% lossless (`inf` dB)** |

*Header size: **6 bytes** total (`seq_len`, `k_speed`, `rpm_param`, `(throttle_bits << 4) | brake_bits`, `flags`). No neural network, no PyTorch, no SciPy, no `malloc()`.*

## Benchmarks

### 1. Zandvoort 100 Hz vs Industry Baselines (`L=128` = `1.28 s`, `2,560 B` FP32, 419 held-out windows)

Run `py evaluate_v2_baselines.py` *(requires `pip install zstandard`)*.

| Codec | Bytes | CR (FP32) | p5 CR | Speed | RPM | RPM Worst | Thr / Brk | Gear |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Zstd-3` (columnar, lossless FP32) | 1020.6 | 2.5x | 2.0x | inf | inf | 0.0 | inf | inf |
| `Zlib-6` (columnar, lossless FP32) | 958.2 | 2.7x | 2.1x | inf | inf | 0.0 | inf | inf |
| **Gorilla XOR** (columnar, lossless FP32) | 801.0 | 3.2x | 2.4x | inf | inf | 0.0 | inf | inf |
| `Zstd-3 + Dict + Shuffle` (lossless FP32) | 703.9 | 3.6x | 2.6x | inf | inf | 0.0 | inf | inf |
| `Zstd-3 DeltaQuant + Dict` (`q=80`, lossy) | 153.4 | 16.7x | 12.4x | 54.01 | 37.46 | 40.0 | 46.7 / 46.1 | inf |
| `Zstd-3 DeltaQuant + Dict` (`q=20`, lossy) | 181.5 | 14.1x | 10.4x | 54.01 | 49.50 | 10.0 | 46.7 / 46.1 | inf |
| `Zstd-3 DeltaQuant` (`q=10`, lossy) | 246.5 | 10.4x | 8.1x | 54.01 | 55.44 | 5.0 | 46.7 / 46.1 | inf |
| **`v2 GR-Delta1` (`K=14, q=80, 5b`)** | **93.9** | **27.3x** | **16.6x** | 45.56 | 37.72 | **40.0** | 46.7 / 46.1 | inf |
| **`v2 GR-Delta1` (`K=14, q=20, 5b`)** | **115.9** | **22.1x** | **14.1x** | 45.56 | 49.54 | **10.0** | 46.7 / 46.1 | inf |
| **`v2 GR-Delta1` (`K=14, q=10, 5b`)** | **129.6** | **19.8x** | **13.0x** | 45.56 | 55.48 | **5.0** | 46.7 / 46.1 | inf |
| `v2 GR-Delta1` (`L=256, K=14, q=80`) | 152.8 | **33.5x** | — | 42.80 | 41.28 | **40.0** | 49.7 / 48.0 | inf |

*Per-window `v2 GR-Delta1` even beats `Zstd-3 DeltaQuant` run across the entire 9-minute session at once (`19.5x / 16.0x / 14.3x`). Note: `Zstd` used `0.2 km/h` uniform quantization on `Speed` (`54.0 dB` vs `45.6 dB` DCT `K=14`).*

### 2. Cross-Track Generalization — Spa-Francorchamps 100 Hz (`51,554` rows, `1.03 MB` FP32)

| Run (`tv2.exe`) | Settings | Output | CR (FP32) | vs INT8 | Encode |
|---|---|---:|---:|---:|---:|
| Zero-shot *(Zandvoort model)* | `L=128, q=10` (`±5 RPM`) | 37,554 B | **27.46x** | 6.86x | 52.1 µs |
| Zero-shot *(Zandvoort model)* | `L=128, q=20` (`±10 RPM`) | 34,278 B | **30.08x** | 7.52x | 42.2 µs |
| Zero-shot *(Zandvoort model)* | `L=128, q=80` (`±40 RPM`) | 31,663 B | **32.56x** | 8.14x | 44.7 µs |
| Zero-shot *(Zandvoort model)* | `L=256, q=80` (`±40 RPM`) | 24,342 B | **42.36x** | 10.59x | 123.8 µs |
| Spa-fit *(`1,725 B` `.bin`)* | `L=128, q=20` (`±10 RPM`) | 32,928 B | **31.31x** | 7.83x | 37.2 µs |
| **Spa-fit *(`1,725 B` `.bin`)*** | **`L=128, q=80` (`±40 RPM`)** | **27,411 B** | **37.62x** | **9.40x** | **49.6 µs** |

*Verified restored CSV (`q=20`): exact `51,554` rows, `MaxRPM = 10.0`, `SpdMAE = 0.095 km/h`, `ThrMAE = 0.06%`, `BrkMAE = 0.0006`, `GearExact = True`.*

### 3. Footprint & Runtime Speed (vs v1 CNN)

| Metric | v1 CNN (`quantized_autoencoder.pth`) | v2 `GR-Delta1` (Python) | v2 `GR-Delta1` (C99 `-O2`) |
|---|---:|---:|---:|
| Shipped model | `92.9 KB` | **`569 B`** (`TV2M` compressed) | **`~1.6 KB` Flash `const`** |
| Runtime RAM | PyTorch runtime | **`3.2 KB`** (`use_lut=False`) / `27 KB` (`uint8` LUT) | **`~3.2 KB` + `~5 KB` stack** |
| Dependencies | PyTorch + SciPy + NumPy | **`numpy` only** | **C99 stdlib only (`0` `malloc`)** |
| Encode / Decode (`L=128`) | `0.45 ms` / — | `0.49 ms` / `0.36 ms` | **`0.047–0.062 ms` / `0.022–0.031 ms`** |

*Cross-language parity test (`test_sim_v2.c`) compiles cleanly with `-Wall -Wextra -Werror -std=c99` and passes **byte-for-byte identical** to Python (`exact_bytes=YES`, `0.000` RPM diff).*

## Quick Start

### 1. Download datasets *(optional: `pip install datasets`)*

```cmd
py download_zandvoort.py
py download_spa.py
```

### 2. Launch the v2 Streamlit dashboard

```cmd
streamlit run app_v2.py
```

Auto-discovers every `.csv` in `data/` with presets (`Balanced`, `High CR L=256`, `±5 RPM`, `Ultra ±10 RPM + 6-bit`), `Custom` sliders, legacy `JPEG-DCT K=52` error overlay, trail-braking zoom, and Rate–Distortion sweep.

### 3. Build & run the standalone C99 CLI (`tv2.exe`)

```cmd
gcc -O2 -Wall -Wextra -Werror -std=c99 c_codec/tv2_cli.c c_codec/sim_v2_codec.c -lm -o tv2.exe

:: Compress / decompress any compatible CSV (auto-detects columns)
tv2.exe compress data\spa_100hz.csv spa.tv2 --q-step 80 --k-speed 14
tv2.exe decompress spa.tv2 spa_restored.csv

:: Adapt to a new car (no recompilation)
py c_codec/export_model_bin.py new_car.csv new_car.bin --q-step 20 --k-speed 14
tv2.exe compress new_car.csv out.tv2 --model new_car.bin
```

See [c_codec/README.md](c_codec/README.md) for all CLI flags, microcontroller integration, and the Python↔C parity test.

## Known Limitations

- Compresses the **5 core channels** (`Speed`, `RPM`, `Throttle`, `Brake`, `nGear`), not the remaining ~80 tyre/suspension/temperature columns yet.
- `tv2.exe` is file-based CLI (not yet hooked directly to live UDP/serial telemetry streams).
