# F1 Telemetry Neural Compressor

Link to streamlit website : https://telemetry-compression.streamlit.app/

Modern Formula 1 cars generate millions of data points per second. Streaming that telemetry live from the edge (the car) to the pit wall requires extreme compression. Traditional math algorithms like Discrete Wavelet Transforms (DWT) hit a hard ceiling when trying to maintain signal fidelity, and standard deep learning models are too massive and slow to run on edge hardware.

This project is an exploration into solving that exact bottleneck. It is a custom-built, edge-optimized **Multi-Scale INT8 Quantized Autoencoder** that compresses telemetry by **~7.8x** while executing in under 1.5 milliseconds on a standard CPU.

![Architecture Diagram](./compression-architecture.png)

## The Engineering Challenges (And How We Solved Them)

### 1. The "Blurry Edge" Problem

Standard Autoencoders act like low-pass filters. They are great at compressing smooth cruising speeds, but when a driver rapidly downshifts or stomps on the brakes, the network blurs those sharp anomalies out.
**The Fix:** We implemented a parallel **Multi-Scale Inception Architecture**. By running two convolutional paths simultaneously—one with a wide `kernel_size=15` for global context, and one with a tight `kernel_size=5` for high-frequency spikes—the network learned to perfectly preserve sharp transients without blurring them.

### 2. Gibbs Ringing & Breaking the Laws of Physics

When a driver goes from 0% to 100% throttle instantly, it creates a mathematical square wave. Because convolutional filters are smooth curves, trying to reconstruct a 90-degree cliff caused the neural network to "overshoot" (predicting 105% throttle) and "undershoot" (predicting -5% throttle).
**The Fix:** We built a custom **Physics-Bounded Layer** directly into the decoder. By applying scaled Sigmoid activations aligned with our Z-score normalisation stats, we mathematically locked the network so it physically cannot output outside of `[0, 100]` for Throttle and `[0, 1]` for Brake. This completely cured the ringing artifacts.

### 3. Semantic Compression (Feature vs Bug)

During evaluation, we noticed the model would sometimes completely ignore a microscopic "blip" on the brake pedal that lasted less than 0.1 seconds, but it would perfectly reconstruct a short, sharp brake tap a few seconds later.
**Why?** Because of the intense 4-channel spatial bottleneck, the network acts as an intelligent _Semantic Filter_. It realized that the 0.1s blip happened during heavy braking and didn't actually change the physical speed or RPM of the car (due to inertia), so it threw the data away to save space. But the isolated tap _did_ change the car's physics, so it memorized it. It literally learned which data points matter.

## Performance Benchmarks

- **Compression Ratio:** **~7.8x** (Achieved via a 4-channel latent bottleneck + Zlib entropy coding).
- **Inference Latency:** **~1.4 ms** per 128-timestep window (Achieved via Quantization-Aware Training, running purely in INT8).
- **Throughput:** **>700 windows compressed per second** on CPU.

## Interactive Dashboard

To prove the model generalizes and doesn't just overfit to a single track, this project includes a live Streamlit dashboard. It evaluates the model on the fly across different tracks (Silverstone, Monaco, Monza, Spa).

**Run the dashboard:**

```bash
streamlit run app.py
```

**Inside the dashboard, you can explore:**

- **Interactive Onion Graphs:** Toggle between Original data, the DWT Baseline, and the CNN.
- **Transient Preservation:** Mathematical proof that the error on heavy-braking zones is virtually identical to steady-state cruising.
- **Quantization Tradeoffs:** A live benchmark proving that our QAT approach hits the tiny footprint of Naive PTQ, but completely recovers the pristine accuracy of an FP32 model.

## CLI Evaluation Scripts

If you prefer testing via terminal, you can run the isolated evaluation suites:

- `python evaluate_compression.py` (Core PSNR & Compression Ratio vs DWT)
- `python evaluate_transient_preservation.py` (Proving the "Anti-Blur" capabilities)
- `python evaluate_quantization_tradeoff.py` (FP32 vs PTQ vs QAT benchmarks)
- `python advanced_evaluation.py` (Structural Similarity and Throughput testing)
- `python src/train.py` (Retrain the model on FastF1 API data)

---

## Updates: Spectral + Sparse Event Codec (True Temporal Compression)

Building on the original INT8 QAT Multi-Scale CNN baseline above, we explored **Spectral State Space / STU** ideas and **signal-class spectral compression** to push past the `4.9x` raw / `~7.5–8.0x` zlib bottleneck (where all `128` timesteps were still kept in the latent).

### What Was Added

1. **Physics-Safe Resampling (`src/preprocessing.py`):** Switched `Brake` and `nGear` resampling from `kind="linear"` to `kind="nearest"`, eliminating artificial fractional transition samples (e.g. `0.4` brake or `4.6` gear) while keeping linear interpolation for continuous channels (`Speed`, `RPM`, `Throttle`).
2. **Standalone Binary Codec (`src/spectral_codec.py`):** Compresses each `128 × 5` (`2560 B` FP32 / `640 B` INT8) window into a self-describing byte payload with **true temporal compression (`128 → K`)**:
   - **Continuous channels (`Speed`, `RPM`, `Throttle`):** Top-$K$ orthonormal **DCT-II** spectral modes (`DC / sqrt(L)` mean as `float16` to avoid high-RPM overflow + `int8` AC coefficients with a shared `float16` scale). Also supports optional **sparse residual spikes (`+r8`)** to patch the 8 worst error points out of 128 timestamps on sharp `Throttle` slams, plus optional **quantized RLE** (`throttle_mode="rle"`) for flat `0%`/`100%` plateaus.
   - **Discrete channels (`Brake`, `nGear`):** Exact change-point event encoding `(initial value, transition indices, new values)`—**lossless (`inf` dB)** with zero blurring or ringing.
   - **No zlib required:** Payloads are already densely packed; running `zlib` on top actually adds ~8–11 bytes of header overhead.
3. **Rate–Distortion Benchmark (`evaluate_spectral_codec.py`):** Benchmarks DWT, INT8 CNN baseline, STU `Hankel K=24`, DCT sweeps, sparse spike residuals, and `RLE` throttle using real serialized wire sizes (`len(encode_window(w))`).
4. **Updated Streamlit Dashboard (`app.py`):** Keeps all 4 original tabs and adds:
   - Sidebar controls for spectral basis (`dct` / `hankel`), per-channel `K` sliders, `Throttle` mode (`dct` + `top-r` or `rle`), and overlay toggles.
   - Side-by-side **CNN QAT vs Spectral + Events** metrics in **Core Metrics** and **Transient Preservation**.
   - A new **Tab 5 (`Spectral Rate–Distortion`)** plotting CR vs PSNR across `DCT-II`, `Hankel`, `RLE`, and the `CNN INT8 + Zlib` baseline.
   - Default preset: **`DCT (16, 52, 32)+r8`** (`~160 B`, **`~16.0x` CR**, lossless `Brake`/`nGear`).

### Architecture Diagram (New Spectral + Sparse Event Codec)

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

### Real-Data Benchmark (`Silverstone 2024 - SAI`, `nearest` preprocessing)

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

### What We Tested & Learned (Honest Ablations)

- **Hybrid STU Encoder (`conv_small` + Hankel `STUBranch` replacing `conv_large`, *prototype removed after ablation*):** Cut trainable encoder parameters by **67.6%** (`4,696` vs `14,504`) and improved `RPM` (`+0.48 dB`) and `nGear` (`+2.23 dB`) in causal mode, but dropped `Throttle` (`-3.44 dB`) and zlib CR (`7.03x` vs `7.96x`) while keeping `raw_cr` fixed at `4.92x`. A symmetric zero-phase non-causal variant lost directionality and trailed causal mode.
- **Hankel Basis vs DCT-II Projection:** Because STU Hankel eigenvectors decay sharply from `t = 0` (built for causal impulse responses), `Hankel K=24` (`117.0 B`) trailed `DCT K=24` (`114.0 B`) by `4.4–7.7 dB` across `Speed`, `RPM`, and `Throttle` on full 128-step windows.
- **Gear-Ratio RPM Residual (`RPM - ratio[nGear] * Speed`):** Eliminated shift sawtooth cliffs on synthetic data, **but hurt real FastF1 `RPM` by `-13 dB`** (`21.05` vs `34.08 dB`) because `nGear` and `RPM` can shift 1 sample apart, creating `±2,000 RPM` spikes. Kept **OFF** by default (experimental toggle in the sidebar).
- **Quantized `RLE` Throttle:** Boosted `Throttle` to **`41.27 dB` (`RLE-5%`)** and **`48.31 dB` (`RLE-2%`)**, though corner-exit ramps make it larger (`~76–89 B` for `Throttle` alone, dropping `RPM K=52` configs to `~13–14x` CR). Kept selectable in the sidebar for straight-heavy tracks like Monza.
- **Throttle Anti-Ringing Ablation (`evaluate_throttle_antiring.py`):** Lanczos spectral tapering hurt `Throttle` by **`-6.6 dB`** (softened sharp cliffs); edge-aware 3-tap median gave a free `+0.4–0.5 dB`; **`3-State + 5-bit partial`** beat both decisively (**`+12.7` to `+14.1 dB`**, `FlatMax 7.9% → 0.3%`, hard `±1.6%` max ramp error, 24% faster).
- **RPM `SDT` Ablation (`evaluate_rpm_sdt.py`):** Swinging Door Trending removed ringing and nearly halved worst-case spikes (`MaxErr 367 → 197 RPM` at `tol=200`), **but used ~2× more bytes** than `JPEG-DCT K=52 + rANS` (`63.1–73.9 B` vs `36.2–37.4 B`) for similar PSNR. Kept `JPEG-DCT + rANS` for `RPM`.
- **RVQ Codebooks & Reference-Lap Delta *(experimental, excluded from dashboard for now)*:**
  - `RVQ` (`src/rvq_codec.py`) hit `27.5–69.1x` on Silverstone and held up on Spain, **but collapsed on unseen Monaco** (`RPM 4.22 dB`) due to out-of-distribution low-speed street-circuit shapes.
  - `Reference-Lap Delta` (`src/ref_lap_codec.py`) reached `21.0–29.2x` on Silverstone laps, but even with same-driver early-lap references and `+r24` spike patches, `RPM`/`Throttle` trailed `JPEG-DCT` at the same `21.0x` CR due to lap-to-lap braking-point drift.

### Additional CLI Benchmark

- `python evaluate_spectral_codec.py` (Full Rate–Distortion comparison: DWT vs CNN vs Hankel vs DCT vs RLE)
- `python evaluate_advanced_codecs.py` (Compares `JPEG-DCT`, `Ref-Lap Delta`, and `RVQ` against uniform `int8` DCT)
- `python evaluate_rvq_generalization.py` (Unseen-track `RVQ` stress test on Spain/Monaco + `Ref-Lap` ablation)
- `python evaluate_rans.py` (Benchmarks lossless `rANS` on top of `JPEG-DCT` across Silverstone, Spain, and Monaco)
- `python evaluate_throttle_antiring.py` (Compares Lanczos, edge-aware median, and 3-State partial encoding for `Throttle`)
- `python evaluate_rpm_sdt.py` (Head-to-head `RPM` benchmark: `JPEG-DCT + rANS` vs `SDT`)
- *(Note: re-run `python src/train.py` if you want to refresh `quantized_autoencoder.pth` on the new `nearest` resampling for a strictly retrained CNN baseline.)*
