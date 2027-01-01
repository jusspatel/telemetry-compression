# F1 Telemetry Compressor — Spectral + Sparse Event Codec

Live Streamlit demo (5 Hz FastF1): https://telemetry-compression.streamlit.app/

> **Project Versions:**
> - **Current (`main`):** Spectral + Sparse Event Codec (`18.9x` CR on 5 Hz FastF1, zero ringing on `Throttle`, lossless `Brake`/`nGear`)
> - **[README_v1.md](README_v1.md)** — Original Multi-Scale INT8 QAT CNN Autoencoder (`~7.5–7.8x` CR)
> - **[README_v2.md](README_v2.md)** — **v2 High-Rate 100 Hz Sim Telemetry** (`GR-Delta1`, standalone zero-malloc C99 `tv2.exe`, `21.6x–42.4x` CR, beats `Zstd` & `Gorilla`)

Building on the original INT8 QAT Multi-Scale CNN baseline ([README_v1.md](README_v1.md)), we pivoted to **signal-class compression** to push past the `4.9x` raw / `~7.5–8.0x` zlib bottleneck (where all `128` timesteps were still kept in the latent).

## What Was Added

1. **Physics-Safe Resampling (`src/preprocessing.py`):** Switched `Brake` and `nGear` resampling from `kind="linear"` to `kind="nearest"`, eliminating artificial fractional transition samples (e.g. `0.4` brake or `4.6` gear) while keeping linear interpolation for continuous channels (`Speed`, `RPM`, `Throttle`).
2. **Standalone Binary Codec (`src/spectral_codec.py`, `src/jpeg_dct_codec.py`, `src/rans_jpeg_codec.py`):** Compresses each `128 × 5` (`2560 B` FP32 / `640 B` INT8) window into a self-describing byte payload with **true temporal compression (`128 → K`)**:
   - **Continuous channels (`Speed`, `RPM`):** Top-$K$ orthonormal **DCT-II** spectral modes (`DC / sqrt(L)` mean as `float16` + banded `8 / 5 / 3` bit AC coefficients with per-band `float16` scales) + lossless **`rANS`** entropy coding.
   - **Throttle:** Exact **3-State change-point mask (`0%` / partial / `100%`) + 5-bit partial packing**—zero cosine waves, zero Gibbs ringing. Optional `DCT + top-r` spikes and quantized `RLE` (`throttle_mode="rle"`) are kept selectable.
   - **Discrete channels (`Brake`, `nGear`):** Exact change-point event encoding `(initial value, transition indices, new values)`—**lossless (`inf` dB)** with zero blurring or ringing.
   - **Zero SciPy:** Pure-NumPy orthonormal `DCT-II` / `IDCT-II` (matches `scipy.fft` to `< 1e-12`).
3. **Interactive Dashboard (`app.py`):** Keeps all 4 original tabs and adds:
   - Sidebar controls for spectral basis (`dct` / `hankel`), per-channel `K` sliders, `Throttle` mode (`3state`, `dct` + `top-r`, or `rle`), and overlay toggles.
   - Side-by-side **CNN QAT vs Spectral + Events** metrics in **Core Metrics** and **Transient Preservation**.
   - A **Tab 5 (`Spectral Rate–Distortion`)** plotting CR vs PSNR across `DCT-II`, `Hankel`, `RLE`, and the `CNN INT8 + Zlib` baseline.

```bash
streamlit run app.py
```

## Architecture Diagram

```mermaid
flowchart LR
    RAW["Raw Window\n5 ch x 128 | 2560 B"]

    subgraph PREP["Resample (5 Hz)"]
        PL["Linear\nSpeed, RPM, Throttle"]
        PN["Nearest\nBrake, nGear"]
    end

    subgraph ENC["Encoder"]
        direction TB
        EC["JPEG-DCT + rANS\nSpeed (16), RPM (52)"]
        ET["3-State + 5-bit Partial\nThrottle (zero ringing)"]
        ED["Change-Point Events\nBrake, nGear"]
    end

    PK[("Binary Packet\n~136 B | ~18.9x CR")]

    subgraph DEC["Decoder"]
        direction TB
        DC["rANS + Inverse DCT-II\nSpeed, RPM"]
        DT["State Map + 5-bit Fill\nThrottle"]
        DD["Event Replay\nBrake, nGear"]
    end

    BND["Range Clamping\nSpeed 0-400 | RPM 0-18000\nBrake & nGear exact | Throttle 0-100"]
    OUT["Reconstructed Window\n5 ch x 128"]

    RAW --> PL --> EC --> PK
    PL --> ET --> PK
    RAW --> PN --> ED --> PK

    PK --> DC --> BND --> OUT
    PK --> DT --> BND
    PK --> DD --> BND

    style RAW fill:#2f3640,stroke:#7f8fa6,color:#f5f6fa
    style OUT fill:#2f3640,stroke:#7f8fa6,color:#f5f6fa
    style PREP fill:#1f2937,stroke:#6b7280,color:#f3f4f6
    style ENC fill:#12263f,stroke:#3b82f6,color:#e5e7eb
    style PK fill:#7c2d12,stroke:#fb923c,color:#fff7ed
    style DEC fill:#12263f,stroke:#3b82f6,color:#e5e7eb
    style BND fill:#0f3a24,stroke:#22c55e,color:#dcfce7
```

*(The Streamlit sidebar also lets you switch Throttle back to `DCT + r8` or `RLE`, and toggle `JPEG-DCT` / `rANS` on or off for live ablations.)*

## Real-Data Benchmark (`Silverstone 2024 - SAI`, `nearest` preprocessing)

| Method | Size / Window | CR (vs FP32) | vs INT8 (640 B) | Encode (ms) | Speed (dB) | RPM (dB) | Throttle (dB) | Brake (dB) | nGear (dB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DWT Baseline (`thr=0.05` raw) | `1476.9 B` | `1.7x` | `0.4x` | — | `215.58` | `297.95` | `247.03` | `332.56` | `inf` |
| CNN INT8 + Zlib *(old linear-trained)* | `340.2 B` *(520 B raw)* | `7.5x` *(`4.9x` raw)* | `1.9x` | `0.446` | `28.45` | `23.04` | `24.84` | `58.45` | `22.93` |
| Hankel `K=24` + Events *(STU ablation)* | `117.0 B` | `21.9x` | `5.0x` | `0.104` | `31.59` | `21.15` | `18.72` | `inf` | `inf` |
| DCT `K=24` + Events | `114.0 B` | `22.4x` | `5.1x` | `0.092` | `39.32` | `26.27` | `23.14` | `inf` | `inf` |
| DCT `K=32` + Events | `138.0 B` | `18.5x` | `4.3x` | `0.093` | `42.34` | `29.19` | `26.03` | `inf` | `inf` |
| **DCT `(16, 52, 40)` + Events** | **`150.0 B`** | **`17.1x`** | **`4.0x`** | **`0.093`** | **`34.48`** | **`34.08`** | **`28.40`** | **`inf`** | **`inf`** |
| **DCT `(16, 52, 32)+r8` + Events** | `160.0 B` | `16.0x` | `4.0x` | `0.237` | `34.48` | `34.08` | `30.90` | `inf` | `inf` |
| **JPEG-DCT `(16, 52, 32)+r8`** | `143.0 B` | `17.9x` | `4.5x` | `0.178` | `34.42` | `32.94` | `30.76` | `inf` | `inf` |
| **JPEG-DCT `(16, 52, 40)` tight** | `122.0 B` | `21.0x` | `5.2x` | `0.133` | `34.01` | `32.91` | `27.71` | `inf` | `inf` |
| **JPEG-DCT + rANS `(16, 52, 32)+r8`** | `135.3 B` | `18.9x` | `4.7x` | `0.189` | `34.42` | `32.94` | `30.93` | `inf` | `inf` |
| **JPEG-DCT + rANS `(16, 52, 40)` tight** | **`113.6 B`** | **`22.5x`** | **`5.6x`** | `0.152` | `34.01` | `32.91` | `27.79` | `inf` | `inf` |
| **rANS + 3-State 5-bit Throttle** *(app default)* | **`135.6 B`** | **`18.9x`** | **`4.7x`** | **`0.144`** | **`34.42`** | **`32.94`** | **`44.82`** | **`inf`** | **`inf`** |

*`JPEG-DCT` (`src/jpeg_dct_codec.py`) packs low/mid/high DCT waves into `8 / 5 / 3–4` bits with per-band `float16` scales; lossless **`rANS`** (`src/rans_jpeg_codec.py`) shrinks AC symbols another **5.0–8.4%** with zero quality loss. Replacing DCT on `Throttle` with **`3-State + 5-bit partial`** eliminates Gibbs ringing completely (`FlatMax 7.9% → 0.3%`), boosts `Throttle` by **`+12.7` to `+14.1 dB`** across Silverstone (`44.82 dB`), unseen Spain (`138.7 B`, **`18.5x`**, `44.57 dB`), and unseen Monaco (`135.9 B`, **`18.8x`**, `41.50 dB`), and runs **24% faster** (`0.144 ms`).*

## What We Tested & Learned (Honest Ablations)

- **Hybrid STU Encoder (`conv_small` + Hankel `STUBranch`, *prototype removed*):** Cut trainable encoder parameters by **67.6%** (`4,696` vs `14,504`) and improved `RPM` (`+0.48 dB`) and `nGear` (`+2.23 dB`) in causal mode, but dropped `Throttle` (`-3.44 dB`) and zlib CR (`7.03x` vs `7.96x`) while keeping `raw_cr` fixed at `4.92x`. A symmetric non-causal variant trailed causal mode.
- **Hankel Basis vs DCT-II Projection:** Hankel eigenvectors decay sharply from `t = 0`, so `Hankel K=24` (`117.0 B`) trailed `DCT K=24` (`114.0 B`) by `4.4–7.7 dB` across `Speed`, `RPM`, and `Throttle` on full 128-step windows.
- **Gear-Ratio RPM Residual (`RPM - ratio[nGear] * Speed`):** Hurt real 5 Hz FastF1 `RPM` by `-13 dB` (`21.05` vs `34.08 dB`) due to 1-sample skew between `nGear` and `RPM`. *(Later solved on synced 100 Hz sim telemetry in [README_v2.md](README_v2.md) using the delta form `GR-Delta1`.)*
- **Quantized `RLE` Throttle:** Boosted `Throttle` to **`41.27 dB` (`RLE-5%`)** and **`48.31 dB` (`RLE-2%`)**, though corner-exit ramps make it larger (`~76–89 B` for `Throttle` alone). Kept selectable in the sidebar.
- **Throttle Anti-Ringing (`evaluate_throttle_antiring.py`):** Lanczos tapering hurt `Throttle` by **`-6.6 dB`**; **`3-State + 5-bit partial`** won decisively (**`+12.7` to `+14.1 dB`**, `FlatMax 7.9% → 0.3%`, hard `±1.6%` max ramp error).
- **RPM `SDT` (`evaluate_rpm_sdt.py`):** Halved worst-case spikes (`MaxErr 367 → 197 RPM` at `tol=200`), **but used ~2× more bytes** than `JPEG-DCT K=52 + rANS` (`63.1–73.9 B` vs `36.2–37.4 B`).
- **RVQ Codebooks & Reference-Lap Delta *(experimental, excluded from dashboard)*:**
  - `RVQ` (`src/rvq_codec.py`) hit `27.5–69.1x` on Silverstone and held on Spain, **but collapsed on unseen Monaco** (`RPM 4.22 dB`).
  - `Reference-Lap Delta` (`src/ref_lap_codec.py`) reached `21.0–29.2x` on Silverstone, but trailed `JPEG-DCT` at the same `21.0x` CR due to lap-to-lap braking-point drift.

## CLI Benchmarks

- `python evaluate_spectral_codec.py` — DWT vs CNN vs Hankel vs DCT vs RLE
- `python evaluate_advanced_codecs.py` — `JPEG-DCT`, `Ref-Lap Delta`, and `RVQ`
- `python evaluate_rvq_generalization.py` — Unseen-track `RVQ` stress test on Spain/Monaco
- `python evaluate_rans.py` — Lossless `rANS` across Silverstone, Spain, and Monaco
- `python evaluate_throttle_antiring.py` — Lanczos vs edge-aware median vs 3-State partial
- `python evaluate_rpm_sdt.py` — `JPEG-DCT + rANS` vs `SDT` for `RPM`
