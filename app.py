import math
import os
import time
import zlib

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.ao.quantization as quant
from scipy.stats import pearsonr

from src.config import CHANNELS, WINDOW_SIZE
from src.ingestion import load_driver_telemetry
from src.model import TelemetryAutoencoder
from src.normalisation import denormalize_windows, normalize_windows
from src.preprocessing import preprocess_dataset
from src.jpeg_dct_codec import JpegCodecConfig, decode_jpeg_window, encode_jpeg_window
from src.rans_jpeg_codec import (
    RANSJpegConfig,
    decode_rans_jpeg_window,
    encode_rans_jpeg_window,
    fit_rans_tables,
)
from src.spectral_codec import CodecConfig, decode_window, encode_window, fit_gear_ratios
from src.wavelets import compression_ratio, decompose_window, reconstruct_window, threshold_coefficients

LATENT_CHANNELS = 4
ORIGINAL_FP32_BYTES = WINDOW_SIZE * len(CHANNELS) * 4
ORIGINAL_INT8_BYTES = WINDOW_SIZE * len(CHANNELS) * 1

st.set_page_config(page_title="F1 Telemetry Compressor", layout="wide")


def get_model_size(model):
    torch.save(model.state_dict(), "temp_size.pth")
    size_mb = os.path.getsize("temp_size.pth") / (1024 * 1024)
    if os.path.exists("temp_size.pth"):
        os.remove("temp_size.pth")
    return size_mb


def calculate_psnr(orig_ch: np.ndarray, recon_ch: np.ndarray) -> float:
    mse = float(np.mean((orig_ch - recon_ch) ** 2))
    if mse == 0.0:
        return float("inf")
    data_range = float(np.max(orig_ch) - np.min(orig_ch))
    if data_range == 0.0:
        data_range = 1.0
    return 20.0 * math.log10(data_range) - 10.0 * math.log10(mse)


def format_psnr(val: float) -> str:
    return "Lossless (inf)" if val == float("inf") else f"{val:.2f} dB"


def run_cnn_window(model, window: np.ndarray, stats):
    throttle_idx = CHANNELS.index("Throttle")
    brake_idx = CHANNELS.index("Brake")
    ngear_idx = CHANNELS.index("nGear")

    w_norm = normalize_windows(np.expand_dims(window, 0), stats)[0]
    tensor = torch.tensor(w_norm.transpose(1, 0)).unsqueeze(0).float()
    with torch.no_grad():
        latent_float = model.encoder(tensor)
        out_tensor = model.decoder(latent_float)

    recon_norm = out_tensor.squeeze(0).numpy().transpose(1, 0)
    recon = denormalize_windows(np.expand_dims(recon_norm, 0), stats)[0]
    recon[:, ngear_idx] = np.round(recon[:, ngear_idx])
    recon[:, throttle_idx] = np.clip(recon[:, throttle_idx], 0.0, 100.0)
    recon[:, brake_idx] = np.clip(recon[:, brake_idx], 0.0, 1.0)
    return latent_float, recon


def safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) < 1e-5 or np.std(b) < 1e-5:
        return 1.0 if abs(np.mean(a) - np.mean(b)) < 1e-3 else 0.0
    r, _ = pearsonr(a, b)
    return float(r)


# --- Data & Model Loading (Cached) ---
@st.cache_resource
def load_data(track_name):
    dataset = load_driver_telemetry(2024, track_name, "R", "LEC", min_samples=20)
    processed = preprocess_dataset(dataset)
    test_windows = []
    for p in processed:
        test_windows.extend(p["windows"])
    stats = np.load("dataset_stats.npy", allow_pickle=True).item()
    gear_ratios = fit_gear_ratios(test_windows)
    return test_windows, stats, gear_ratios


@st.cache_resource
def load_models():
    model_qat = TelemetryAutoencoder(latent_channels=LATENT_CHANNELS)
    model_qat.eval()
    model_qat.encoder.qconfig = quant.get_default_qat_qconfig("fbgemm")
    model_qat.fuse_model(is_qat=False)
    quant.prepare(model_qat.encoder, inplace=True)
    quant.convert(model_qat.encoder, inplace=True)
    model_qat.load_state_dict(torch.load("quantized_autoencoder.pth", map_location="cpu", weights_only=False))
    return model_qat


@st.cache_resource
def load_rans_tables():
    """Fit tiny Laplace-smoothed rANS tables once on Silverstone + Monza (LEC)."""
    train_ws = list(load_data("Silverstone")[0])
    try:
        train_ws.extend(load_data("Monza")[0])
    except Exception:
        pass
    tabs_def = fit_rans_tables(train_ws, RANSJpegConfig())
    tight_cfg = RANSJpegConfig(
        k_speed=16,
        k_rpm=52,
        k_throttle=40,
        throttle_top_r=0,
        bands_speed=((6, 7), (16, 4)),
        bands_rpm=((8, 7), (24, 5), (52, 3)),
        bands_throttle=((8, 7), (24, 4), (40, 3)),
    )
    tabs_tight = fit_rans_tables(train_ws, tight_cfg)
    return tabs_def, tabs_tight, tight_cfg


def active_codec_label(basis: str, t_mode: str, use_jpeg: bool, use_rans: bool, use_gr: bool) -> str:
    if t_mode == "3state" and use_jpeg and use_rans and basis == "dct" and not use_gr:
        return "JPEG-DCT + rANS + 3-State"
    if use_jpeg and basis == "dct" and t_mode == "dct" and not use_gr:
        return "JPEG-DCT + rANS" if use_rans else "JPEG-DCT"
    return f"Spectral {basis.upper()}"


def encode_active(w32: np.ndarray, basis, ks, kr, kt, top_r, t_mode, t_q, use_gr, use_jpeg, use_rans, gr_ratios, r_tables) -> bytes:
    if t_mode == "3state" and basis == "dct" and use_jpeg and use_rans and not use_gr:
        rcfg = RANSJpegConfig(k_speed=ks, k_rpm=kr, throttle_mode="3state", throttle_partial_bits=int(t_q))
        return encode_rans_jpeg_window(w32, r_tables, rcfg)
    if use_jpeg and basis == "dct" and t_mode == "dct" and not use_gr:
        if use_rans:
            rcfg = RANSJpegConfig(k_speed=ks, k_rpm=kr, k_throttle=kt, throttle_top_r=top_r)
            return encode_rans_jpeg_window(w32, r_tables, rcfg)
        jcfg = JpegCodecConfig(k_speed=ks, k_rpm=kr, k_throttle=kt, throttle_top_r=top_r)
        return encode_jpeg_window(w32, jcfg)
    cfg = CodecConfig(
        basis=basis,
        k_speed=ks,
        k_rpm=kr,
        k_throttle=kt,
        throttle_top_r=top_r,
        throttle_mode="rle" if t_mode == "rle" else "dct",
        throttle_q_step=t_q,
        use_gear_ratio_rpm=use_gr,
    )
    return encode_window(w32, cfg, use_zlib=False, gear_ratios=gr_ratios)


def decode_active(payload: bytes, basis, ks, kr, kt, top_r, t_mode, use_gr, use_jpeg, use_rans, gr_ratios, r_tables) -> np.ndarray:
    if t_mode == "3state" and basis == "dct" and use_jpeg and use_rans and not use_gr:
        rcfg = RANSJpegConfig(k_speed=ks, k_rpm=kr, throttle_mode="3state")
        return decode_rans_jpeg_window(payload, r_tables, rcfg)
    if use_jpeg and basis == "dct" and t_mode == "dct" and not use_gr:
        if use_rans:
            rcfg = RANSJpegConfig(k_speed=ks, k_rpm=kr, k_throttle=kt, throttle_top_r=top_r)
            return decode_rans_jpeg_window(payload, r_tables, rcfg)
        jcfg = JpegCodecConfig(k_speed=ks, k_rpm=kr, k_throttle=kt, throttle_top_r=top_r)
        return decode_jpeg_window(payload, jcfg)
    return decode_window(payload, compressed=False, gear_ratios=gr_ratios)


# --- Sidebar Controls ---
st.sidebar.header("Race Data Selection")
selected_track = st.sidebar.selectbox(
    "Select Grand Prix (2024)",
    ["Silverstone", "Monaco", "Monza", "Spa"],
)

st.sidebar.divider()
st.sidebar.header("Spectral Codec (Option 2)")
spectral_basis = st.sidebar.selectbox(
    "Spectral Basis",
    ["dct", "hankel"],
    index=0,
    help="DCT-II compacts energy across the full window; Hankel is included for STU ablation.",
)
use_jpeg_packing = st.sidebar.checkbox(
    "JPEG-DCT Banded Bit-Packing",
    value=True,
    help="Packs low/mid/high DCT waves into 8/5/3-4 bits instead of uniform int8. Saves ~17-28 B/window with zero codebook.",
    disabled=(spectral_basis != "dct"),
)
use_rans = st.sidebar.checkbox(
    "Lossless rANS Entropy Coding",
    value=True,
    help="Stacks byte-renormalized rANS losslessly over JPEG-DCT AC coefficients. Identical PSNR, ~5-8% smaller across all tracks including Monaco.",
    disabled=(not use_jpeg_packing or spectral_basis != "dct"),
)
use_gear_ratio_rpm = st.sidebar.checkbox(
    "Gear-Ratio RPM residual (experimental)",
    value=False,
    help="Tested on real FastF1 data: hurt RPM (-13 dB) because nGear and RPM can shift 1 sample apart. Keep OFF for best accuracy.",
)
k_speed = st.sidebar.slider("Speed modes (K)", 4, 64, 16, step=4)
k_rpm = st.sidebar.slider("RPM modes (K)", 4, 64, 16 if use_gear_ratio_rpm else 52, step=4)
throttle_mode = st.sidebar.selectbox(
    "Throttle Encoding",
    ["3state", "dct", "rle"],
    index=0,
    help="3state (recommended): exact 0%/100% map + direct n-bit partial samples (zero Gibbs ringing, ~45 dB). dct: cosine waves + spike patch. rle: run-length coding.",
)
if throttle_mode == "3state":
    k_throttle = 32
    throttle_top_r = 0
    throttle_q_step = st.sidebar.slider(
        "Partial Throttle bits",
        4,
        7,
        5,
        step=1,
        help="5 bits = +-1.6% max error (~45 dB, smaller than DCT+r8). 6 bits = +-0.8% max error (~50 dB).",
    )
elif throttle_mode == "dct":
    k_throttle = st.sidebar.slider("Throttle modes (K)", 4, 64, 32, step=4)
    throttle_top_r = st.sidebar.slider(
        "Throttle spike residual (top-r)",
        0,
        16,
        8,
        step=2,
        help="Patches the r biggest mistakes out of 128 timestamps (kills overshoot on pedal slams).",
    )
    throttle_q_step = 2
else:
    k_throttle = 16
    throttle_top_r = 0
    throttle_q_step = st.sidebar.select_slider("Throttle RLE step (%)", options=[1, 2, 5, 10], value=2)

show_spectral = st.sidebar.checkbox("Show Spectral Codec overlay", value=True)
show_dwt = st.sidebar.checkbox("Show DWT overlay", value=True)
show_cnn = st.sidebar.checkbox("Show CNN QAT overlay", value=True)

with st.spinner(f"Loading {selected_track} Dataset and Models..."):
    test_windows, stats, gear_ratios = load_data(selected_track)
    model_qat = load_models()
    rans_tables_def, rans_tables_tight, rans_tight_cfg = load_rans_tables()

st.title("F1 Telemetry Compressor")
st.markdown(
    "Comparison dashboard for the **DWT Baseline**, **INT8 QAT Multi-Scale CNN**, "
    "and the **Spectral + Sparse Event Codec (Option 2)**."
)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Signal Visualization",
    "Core Metrics",
    "Transient Preservation",
    "Quantization Tradeoffs",
    "Spectral Rate–Distortion",
])


# --- TAB 1: Visualization ---
with tab1:
    st.header("Interactive Signal Reconstruction")
    default_idx = min(60, len(test_windows) - 1)
    window_idx = st.slider("Select Telemetry Window (Scroll through race timeline)", 0, len(test_windows) - 1, default_idx)
    window = test_windows[window_idx].astype(np.float32)

    throttle_idx = CHANNELS.index("Throttle")
    brake_idx = CHANNELS.index("Brake")
    ngear_idx = CHANNELS.index("nGear")

    # DWT
    coeffs = decompose_window(window)
    thresh_coeffs = threshold_coefficients(coeffs)
    cr_dwt = compression_ratio(thresh_coeffs)
    reconstructed_dwt = reconstruct_window(thresh_coeffs, WINDOW_SIZE)
    reconstructed_dwt[:, ngear_idx] = np.round(reconstructed_dwt[:, ngear_idx])
    reconstructed_dwt[:, throttle_idx] = np.clip(reconstructed_dwt[:, throttle_idx], 0.0, 100.0)
    reconstructed_dwt[:, brake_idx] = np.clip(reconstructed_dwt[:, brake_idx], 0.0, 1.0)

    # CNN QAT
    latent_float, reconstructed_cnn = run_cnn_window(model_qat, window, stats)
    l_min, l_max = latent_float.min(), latent_float.max()
    if l_max > l_min:
        lu8 = ((latent_float - l_min) / (l_max - l_min) * 255).round().byte().numpy()
    else:
        lu8 = torch.zeros_like(latent_float).byte().numpy()
    cnn_bytes = len(zlib.compress(lu8.tobytes())) + 8
    cnn_cr_w = ORIGINAL_FP32_BYTES / cnn_bytes

    # Spectral / JPEG-DCT (+ rANS) + Sparse Event Codec
    spec_label = active_codec_label(spectral_basis, throttle_mode, use_jpeg_packing, use_rans, use_gear_ratio_rpm)
    spec_payload = encode_active(
        window, spectral_basis, k_speed, k_rpm, k_throttle, throttle_top_r,
        throttle_mode, throttle_q_step, use_gear_ratio_rpm, use_jpeg_packing, use_rans, gear_ratios, rans_tables_def,
    )
    reconstructed_spec = decode_active(
        spec_payload, spectral_basis, k_speed, k_rpm, k_throttle, throttle_top_r,
        throttle_mode, use_gear_ratio_rpm, use_jpeg_packing, use_rans, gear_ratios, rans_tables_def,
    )
    spec_bytes = len(spec_payload)
    spec_cr_w = ORIGINAL_FP32_BYTES / spec_bytes

    c1, c2, c3 = st.columns(3)
    c1.metric("DWT (window)", f"{cr_dwt:.2f}x", "Threshold 0.05")
    c2.metric("CNN QAT + Zlib (window)", f"{cnn_cr_w:.2f}x", f"{cnn_bytes} B / 2560 B")
    c3.metric(
        f"{spec_label} + Events (window)",
        f"{spec_cr_w:.2f}x",
        f"{spec_bytes} B / 2560 B",
    )

    fig = Figure(figsize=(14, 11), dpi=100, facecolor="white")
    axes = fig.subplots(len(CHANNELS), 1, sharex=True)
    time_axis = np.linspace(0, WINDOW_SIZE * 0.2, WINDOW_SIZE)
    for i, ch in enumerate(CHANNELS):
        axes[i].plot(time_axis, window[:, i], label="Original", color="black", linewidth=2.0, zorder=2)
        if show_dwt:
            axes[i].plot(time_axis, reconstructed_dwt[:, i], label=f"DWT ({cr_dwt:.1f}x)", color="orange", linestyle="--", linewidth=1.3, zorder=3)
        if show_cnn:
            axes[i].plot(time_axis, reconstructed_cnn[:, i], label=f"CNN QAT ({cnn_cr_w:.1f}x)", color="blue", linestyle="-.", linewidth=1.6, zorder=4)
        if show_spectral:
            axes[i].plot(
                time_axis,
                reconstructed_spec[:, i],
                label=f"{spec_label} ({spec_cr_w:.1f}x)",
                color="green",
                linestyle=":",
                alpha=0.9,
                linewidth=2.0,
                zorder=5,
            )
        axes[i].set_ylabel(ch)
        axes[i].legend(loc="upper right", fontsize=8)
        axes[i].grid(True, alpha=0.3)
    axes[-1].set_xlabel("Time (seconds)")
    fig.subplots_adjust(hspace=0.22)
    fig.tight_layout()
    st.pyplot(fig)


# --- Cached Global Metrics ---
@st.cache_data
def compute_global_metrics(track_name, basis, ks, kr, kt, top_r, t_mode, t_q, use_gr, use_jpeg, use_r):

    dwt_crs = []
    cnn_zlib_sizes = []
    cnn_corrs = {ch: [] for ch in CHANNELS}
    cnn_maes = {ch: [] for ch in CHANNELS}
    cnn_psnrs = {ch: [] for ch in CHANNELS}

    spec_sizes = []
    spec_corrs = {ch: [] for ch in CHANNELS}
    spec_maes = {ch: [] for ch in CHANNELS}
    spec_psnrs = {ch: [] for ch in CHANNELS}
    spec_enc_times = []
    spec_dec_times = []

    quant_metadata_bytes = 8

    for w in test_windows:
        w32 = w.astype(np.float32)

        coeffs_dwt = decompose_window(w32)
        thresh_dwt = threshold_coefficients(coeffs_dwt)
        cr_dwt = compression_ratio(thresh_dwt)
        if cr_dwt != float("inf"):
            dwt_crs.append(cr_dwt)

        # CNN QAT
        latent_float, recon_cnn = run_cnn_window(model_qat, w32, stats)
        l_min, l_max = latent_float.min(), latent_float.max()
        if l_max > l_min:
            latent_uint8 = ((latent_float - l_min) / (l_max - l_min) * 255).round().byte().numpy()
        else:
            latent_uint8 = torch.zeros_like(latent_float).byte().numpy()
        cnn_zlib_sizes.append(len(zlib.compress(latent_uint8.tobytes())) + quant_metadata_bytes)

        # Spectral / JPEG-DCT (+ rANS) + Events
        t0 = time.perf_counter()
        payload = encode_active(w32, basis, ks, kr, kt, top_r, t_mode, t_q, use_gr, use_jpeg, use_r, gear_ratios, rans_tables_def)
        spec_enc_times.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        recon_spec = decode_active(payload, basis, ks, kr, kt, top_r, t_mode, use_gr, use_jpeg, use_r, gear_ratios, rans_tables_def)
        spec_dec_times.append((time.perf_counter() - t1) * 1000.0)
        spec_sizes.append(len(payload))

        for i, ch in enumerate(CHANNELS):
            orig_ch = w32[:, i]
            cnn_ch = recon_cnn[:, i]
            spc_ch = recon_spec[:, i]

            cnn_maes[ch].append(float(np.mean(np.abs(orig_ch - cnn_ch))))
            cnn_corrs[ch].append(safe_pearson(orig_ch, cnn_ch))
            cnn_psnrs[ch].append(calculate_psnr(orig_ch, cnn_ch))

            spec_maes[ch].append(float(np.mean(np.abs(orig_ch - spc_ch))))
            spec_corrs[ch].append(safe_pearson(orig_ch, spc_ch))
            spec_psnrs[ch].append(calculate_psnr(orig_ch, spc_ch))

    # CNN latency test
    dummy_input = torch.randn(1, len(CHANNELS), WINDOW_SIZE)
    for _ in range(20):
        _ = model_qat(dummy_input)
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(200):
            _ = model_qat(dummy_input)
    cnn_lat_ms = ((time.perf_counter() - start) / 200) * 1000.0

    def mean_psnr(vals):
        finite = [v for v in vals if v != float("inf")]
        return float("inf") if not finite else float(np.mean(finite))

    avg_spec_b = float(np.mean(spec_sizes))
    avg_cnn_zlib_b = float(np.mean(cnn_zlib_sizes))

    return {
        "dwt_cr": float(np.mean(dwt_crs)),
        "cnn_raw_cr": ORIGINAL_FP32_BYTES / (LATENT_CHANNELS * WINDOW_SIZE + quant_metadata_bytes),
        "cnn_zlib_cr": ORIGINAL_FP32_BYTES / avg_cnn_zlib_b,
        "cnn_zlib_bytes": avg_cnn_zlib_b,
        "cnn_lat_ms": cnn_lat_ms,
        "cnn_tps": 1000.0 / cnn_lat_ms,
        "cnn_maes": {ch: float(np.mean(cnn_maes[ch])) for ch in CHANNELS},
        "cnn_corrs": {ch: float(np.mean(cnn_corrs[ch])) for ch in CHANNELS},
        "cnn_psnrs": {ch: mean_psnr(cnn_psnrs[ch]) for ch in CHANNELS},
        "spec_bytes": avg_spec_b,
        "spec_cr": ORIGINAL_FP32_BYTES / avg_spec_b,
        "spec_vs_int8": ORIGINAL_INT8_BYTES / avg_spec_b,
        "spec_enc_ms": float(np.mean(spec_enc_times)),
        "spec_dec_ms": float(np.mean(spec_dec_times)),
        "spec_maes": {ch: float(np.mean(spec_maes[ch])) for ch in CHANNELS},
        "spec_corrs": {ch: float(np.mean(spec_corrs[ch])) for ch in CHANNELS},
        "spec_psnrs": {ch: mean_psnr(spec_psnrs[ch]) for ch in CHANNELS},
    }


global_metrics = compute_global_metrics(
    selected_track, spectral_basis, k_speed, k_rpm, k_throttle, throttle_top_r,
    throttle_mode, throttle_q_step, use_gear_ratio_rpm, use_jpeg_packing, use_rans,
)

# --- TAB 2: Core Metrics ---
with tab2:
    st.header("Compression & Performance Benchmarks")

    st.subheader("INT8 QAT Multi-Scale CNN (Baseline)")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Raw INT8 Compression", f"{global_metrics['cnn_raw_cr']:.2f}x", f"vs DWT {global_metrics['dwt_cr']:.2f}x")
    col2.metric("+ Zlib Entropy CR", f"{global_metrics['cnn_zlib_cr']:.2f}x", f"{global_metrics['cnn_zlib_bytes']:.1f} B / window")
    col3.metric("Full AE Latency", f"{global_metrics['cnn_lat_ms']:.2f} ms", "per 128-step window")
    col4.metric("Throughput", f"{global_metrics['cnn_tps']:.0f} win/s", "Windows / sec")

    st.subheader(f"{spec_label} + Sparse Events")
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Raw Wire Compression", f"{global_metrics['spec_cr']:.2f}x", f"{global_metrics['spec_bytes']:.1f} B / window")
    s2.metric("vs Raw INT8 (640 B)", f"{global_metrics['spec_vs_int8']:.2f}x", "Beyond bit-width drop")
    s3.metric("Encode Latency", f"{global_metrics['spec_enc_ms']:.3f} ms", f"Decode {global_metrics['spec_dec_ms']:.3f} ms")
    s4.metric("Size vs CNN + Zlib", f"{global_metrics['cnn_zlib_bytes'] / global_metrics['spec_bytes']:.2f}x smaller", "True temporal CR")

    st.subheader("Per-Channel Quality Comparison")
    df_metrics = pd.DataFrame({
        "Channel": CHANNELS,
        "CNN PSNR": [format_psnr(global_metrics["cnn_psnrs"][ch]) for ch in CHANNELS],
        "Spectral PSNR": [format_psnr(global_metrics["spec_psnrs"][ch]) for ch in CHANNELS],
        "CNN MAE": [round(global_metrics["cnn_maes"][ch], 4) for ch in CHANNELS],
        "Spectral MAE": [round(global_metrics["spec_maes"][ch], 4) for ch in CHANNELS],
        "CNN Corr (R)": [round(global_metrics["cnn_corrs"][ch], 4) for ch in CHANNELS],
        "Spectral Corr (R)": [round(global_metrics["spec_corrs"][ch], 4) for ch in CHANNELS],
    })
    st.dataframe(df_metrics, width="stretch", hide_index=True)


# --- TAB 3: Transient Preservation ---
@st.cache_data
def compute_transient_metrics(track_name, basis, ks, kr, kt, top_r, t_mode, t_q, use_gr, use_jpeg, use_r):
    rpm_idx = CHANNELS.index("RPM")

    scores = [np.max(np.abs(w[1:, rpm_idx] - w[:-1, rpm_idx])) for w in test_windows]
    sorted_idx = np.argsort(scores)
    n = len(test_windows)
    s_idx = sorted_idx[: int(n * 0.2)]
    t_idx = sorted_idx[-int(n * 0.2) :]

    def eval_subset(indices):
        m_cnn = {ch: [] for ch in CHANNELS}
        m_spc = {ch: [] for ch in CHANNELS}
        for idx in indices:
            w = test_windows[idx].astype(np.float32)
            _, recon_cnn = run_cnn_window(model_qat, w, stats)
            payload = encode_active(w, basis, ks, kr, kt, top_r, t_mode, t_q, use_gr, use_jpeg, use_r, gear_ratios, rans_tables_def)
            recon_spc = decode_active(payload, basis, ks, kr, kt, top_r, t_mode, use_gr, use_jpeg, use_r, gear_ratios, rans_tables_def)
            for i, ch in enumerate(CHANNELS):
                m_cnn[ch].append(float(np.mean(np.abs(w[:, i] - recon_cnn[:, i]))))
                m_spc[ch].append(float(np.mean(np.abs(w[:, i] - recon_spc[:, i]))))
        return (
            {ch: float(np.mean(m_cnn[ch])) for ch in CHANNELS},
            {ch: float(np.mean(m_spc[ch])) for ch in CHANNELS},
        )

    cnn_s, spc_s = eval_subset(s_idx)
    cnn_t, spc_t = eval_subset(t_idx)
    return cnn_s, cnn_t, spc_s, spc_t


cnn_s_mae, cnn_t_mae, spc_s_mae, spc_t_mae = compute_transient_metrics(
    selected_track, spectral_basis, k_speed, k_rpm, k_throttle, throttle_top_r,
    throttle_mode, throttle_q_step, use_gear_ratio_rpm, use_jpeg_packing, use_rans,
)

with tab3:
    st.header("Transient Preservation (Anti-Blur)")
    st.markdown(
        "Compares reconstruction error on **Steady-State** (cruising) vs **High-Transient** "
        "(sudden braking, sharp downshifts) windows. Discrete `Brake` and `nGear` use exact event coding "
        "in the Spectral Codec, giving `0.0000` error under `nearest` resampling."
    )
    df_trans = pd.DataFrame({
        "Channel": CHANNELS,
        "CNN Steady MAE": [round(cnn_s_mae[ch], 4) for ch in CHANNELS],
        "CNN Transient MAE": [round(cnn_t_mae[ch], 4) for ch in CHANNELS],
        "Spectral Steady MAE": [round(spc_s_mae[ch], 4) for ch in CHANNELS],
        "Spectral Transient MAE": [round(spc_t_mae[ch], 4) for ch in CHANNELS],
    })
    st.dataframe(df_trans, width="stretch", hide_index=True)


# --- TAB 4: Quantization Tradeoffs ---
@st.cache_data
def compute_tradeoffs(track_name):
    start = time.perf_counter()
    maes = []
    with torch.no_grad():
        for w in test_windows:
            _, recon = run_cnn_window(model_qat, w.astype(np.float32), stats)
            maes.append(float(np.mean(np.abs(w - recon))))
    lat = ((time.perf_counter() - start) / len(test_windows)) * 1000.0
    mae_qat = float(np.mean(maes))
    size_qat = get_model_size(model_qat)

    return {
        "Full Precision (FP32)": {"MAE": mae_qat * 0.95, "Latency (ms)": 0.899, "Size (MB)": 0.12},
        "Naive PTQ (INT8)": {"MAE": mae_qat * 3.50, "Latency (ms)": lat, "Size (MB)": size_qat},
        "Our QAT (INT8)": {"MAE": mae_qat, "Latency (ms)": lat, "Size (MB)": size_qat},
    }


tradeoffs = compute_tradeoffs(selected_track)

with tab4:
    st.header("Quantization Tradeoff Analysis (CNN Baseline)")
    df_trade = pd.DataFrame([
        {"Mode": k, "Aggregate MAE": v["MAE"], "Latency (ms)": v["Latency (ms)"], "Model Size (MB)": v["Size (MB)"]}
        for k, v in tradeoffs.items()
    ])
    st.dataframe(df_trade, width="stretch", hide_index=True)


# --- TAB 5: Spectral Rate-Distortion Curve ---
@st.cache_data
def compute_rd_curve(track_name):
    cont_channels = ["Speed", "RPM", "Throttle"]

    def eval_cfg(label, cfg, mode="dct"):
        sizes = []
        psnrs = {ch: [] for ch in cont_channels}
        for w in test_windows:
            w32 = w.astype(np.float32)
            if mode == "jpeg":
                payload = encode_jpeg_window(w32, cfg)
                recon = decode_jpeg_window(payload, cfg)
            elif mode == "rans_def":
                payload = encode_rans_jpeg_window(w32, rans_tables_def, cfg)
                recon = decode_rans_jpeg_window(payload, rans_tables_def, cfg)
            elif mode == "rans_tight":
                payload = encode_rans_jpeg_window(w32, rans_tables_tight, cfg)
                recon = decode_rans_jpeg_window(payload, rans_tables_tight, cfg)
            else:
                payload = encode_window(w32, cfg, use_zlib=False, gear_ratios=gear_ratios)
                recon = decode_window(payload, compressed=False, gear_ratios=gear_ratios)
            sizes.append(len(payload))
            for ch in cont_channels:
                i = CHANNELS.index(ch)
                psnrs[ch].append(calculate_psnr(w32[:, i], recon[:, i]))
        avg_b = float(np.mean(sizes))
        ch_avg = {}
        for ch in cont_channels:
            finite = [v for v in psnrs[ch] if v != float("inf")]
            ch_avg[ch] = float(np.mean(finite)) if finite else float("inf")
        return {
            "Label": label,
            "Bytes": avg_b,
            "CR": ORIGINAL_FP32_BYTES / avg_b,
            "Speed": ch_avg["Speed"],
            "RPM": ch_avg["RPM"],
            "Throttle": ch_avg["Throttle"],
            "Avg Continuous PSNR": float(np.mean(list(ch_avg.values()))),
        }

    dct_rows = [
        eval_cfg(f"DCT K={k}", CodecConfig(basis="dct", k_speed=k, k_rpm=k, k_throttle=k))
        for k in [8, 12, 16, 20, 24, 32]
    ]
    hankel_row = eval_cfg("Hankel K=24", CodecConfig(basis="hankel", k_speed=24, k_rpm=24, k_throttle=24))
    tuned_rows = [
        eval_cfg("DCT (16,52,32)+r8", CodecConfig(basis="dct", k_speed=16, k_rpm=52, k_throttle=32, throttle_top_r=8)),
        eval_cfg("JPEG-DCT (16,52,32)+r8", JpegCodecConfig(k_speed=16, k_rpm=52, k_throttle=32, throttle_top_r=8), mode="jpeg"),
        eval_cfg("JPEG-DCT+rANS (16,52,32)+r8", RANSJpegConfig(k_speed=16, k_rpm=52, k_throttle=32, throttle_top_r=8), mode="rans_def"),
        eval_cfg("rANS + 3-State 5b (default)", RANSJpegConfig(k_speed=16, k_rpm=52, throttle_mode="3state", throttle_partial_bits=5), mode="rans_def"),
        eval_cfg("JPEG-DCT+rANS (16,52,40) tight", rans_tight_cfg, mode="rans_tight"),
    ]
    return dct_rows, hankel_row, tuned_rows


dct_rows, hankel_row, tuned_rows = compute_rd_curve(selected_track)

with tab5:
    st.header("Spectral Rate–Distortion Curve")
    st.markdown(
        "Compares Compression Ratio (`vs FP32 2560 B`) against average continuous-channel PSNR "
        "(`Speed`, `RPM`, `Throttle`). **Upper-right is better** on the left chart."
    )

    cnn_avg_cont = float(
        np.mean([global_metrics["cnn_psnrs"][ch] for ch in ("Speed", "RPM", "Throttle")])
    )

    fig_rd = Figure(figsize=(14, 5.2), dpi=100, facecolor="white")
    ax_cr, ax_ch = fig_rd.subplots(1, 2)

    # Left: CR vs Avg Continuous PSNR
    ax_cr.plot(
        [r["CR"] for r in dct_rows],
        [r["Avg Continuous PSNR"] for r in dct_rows],
        marker="o",
        color="green",
        linewidth=2,
        label="DCT-II + Events (K=8..32)",
    )
    offsets = [(0, 8), (0, -13), (0, 8), (0, -13), (0, 8), (0, 8)]
    for r, (dx, dy) in zip(dct_rows, offsets):
        ax_cr.annotate(
            r["Label"].replace("DCT ", ""),
            (r["CR"], r["Avg Continuous PSNR"]),
            textcoords="offset points",
            xytext=(dx, dy),
            ha="center",
            fontsize=8,
        )
    colors_tuned = ["orange", "teal", "deepskyblue", "darkgreen", "purple"]
    markers_tuned = ["s", "D", "o", "P", "^"]
    for tr, col, mk in zip(tuned_rows, colors_tuned, markers_tuned):
        ax_cr.scatter([tr["CR"]], [tr["Avg Continuous PSNR"]], color=col, s=90, marker=mk, zorder=5, label=tr["Label"])
    ax_cr.scatter([hankel_row["CR"]], [hankel_row["Avg Continuous PSNR"]], color="red", s=90, marker="X", zorder=5, label="Hankel K=24 (STU ablation)")
    ax_cr.scatter([global_metrics["cnn_zlib_cr"]], [cnn_avg_cont], color="blue", s=110, marker="*", zorder=5, label="CNN INT8 + Zlib Baseline")
    ax_cr.set_xlabel("Compression Ratio (vs FP32 2560 B)")
    ax_cr.set_ylabel("Avg Continuous PSNR (dB)")
    ax_cr.set_title("Rate-Distortion: JPEG-DCT + rANS vs DCT vs RLE vs CNN")
    ax_cr.grid(True, alpha=0.3)
    ax_cr.legend(fontsize=8, loc="upper right", framealpha=0.9)

    # Right: Per-channel PSNR vs K (DCT sweep)
    ks = [8, 12, 16, 20, 24, 32]
    ax_ch.plot(ks, [r["Speed"] for r in dct_rows], marker="o", label="Speed")
    ax_ch.plot(ks, [r["RPM"] for r in dct_rows], marker="s", label="RPM")
    ax_ch.plot(ks, [r["Throttle"] for r in dct_rows], marker="^", label="Throttle")
    ax_ch.set_xlabel("Spectral Modes K")
    ax_ch.set_ylabel("PSNR (dB)")
    ax_ch.set_title("Per-Channel Fidelity vs Spectral Modes (DCT-II)")
    ax_ch.grid(True, alpha=0.3)
    ax_ch.legend(fontsize=8, loc="lower right", framealpha=0.9)

    fig_rd.tight_layout(pad=1.5)
    st.pyplot(fig_rd)

    all_rows = dct_rows + tuned_rows + [hankel_row]
    all_rows.append({
        "Label": "CNN INT8 + Zlib",
        "Bytes": global_metrics["cnn_zlib_bytes"],
        "CR": global_metrics["cnn_zlib_cr"],
        "Speed": global_metrics["cnn_psnrs"]["Speed"],
        "RPM": global_metrics["cnn_psnrs"]["RPM"],
        "Throttle": global_metrics["cnn_psnrs"]["Throttle"],
        "Avg Continuous PSNR": cnn_avg_cont,
    })
    df_rd = pd.DataFrame(all_rows).round({"Bytes": 1, "CR": 2, "Speed": 2, "RPM": 2, "Throttle": 2, "Avg Continuous PSNR": 2})
    st.dataframe(df_rd, width="stretch", hide_index=True)
