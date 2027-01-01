"""
v2 High-Rate Sim Telemetry Compressor Dashboard (100 Hz Assetto Corsa — Zandvoort).

Run separately from v1's app.py:
    streamlit run app_v2.py
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure
from scipy.stats import pearsonr

from src.config import CHANNELS
from src.sim_v2_codec import (
    RPM_MODE_D1,
    RPM_MODE_DCT,
    RPM_MODE_GR_D1,
    SimV2Config,
    decode_sim_v2,
    encode_sim_v2,
    fit_gear_ratios,
    fit_sim_v2_tables,
)

CSV_DIR = Path("data")
SAMPLE_RATE_HZ = 100.0

st.set_page_config(page_title="Telemetry Compressor v2 (100 Hz)", layout="wide")


def calc_psnr(orig: np.ndarray, recon: np.ndarray) -> float:
    mse = float(np.mean((orig - recon) ** 2))
    if mse == 0.0:
        return float("inf")
    rng = float(np.max(orig) - np.min(orig)) or 1.0
    return 20.0 * math.log10(rng) - 10.0 * math.log10(mse)


def fmt_psnr(v: float) -> str:
    return "Lossless (inf)" if v == float("inf") else f"{v:.2f} dB"


def safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) < 1e-5 or np.std(b) < 1e-5:
        return 1.0 if abs(float(np.mean(a) - np.mean(b))) < 1e-3 else 0.0
    r, _ = pearsonr(a, b)
    return float(r)


@st.cache_resource
def load_sim_array(path_str: str) -> np.ndarray:
    df = pd.read_csv(path_str)
    arr = np.stack(
        [
            df["speed_kmh"].to_numpy(dtype=np.float32),
            df["rpms"].to_numpy(dtype=np.float32),
            df["throttle"].to_numpy(dtype=np.float32) * 100.0,
            df["brake"].to_numpy(dtype=np.float32),
            df["gear"].to_numpy(dtype=np.float32),
        ],
        axis=1,
    )
    return arr[np.all(np.isfinite(arr), axis=1)]


@st.cache_resource
def split_windows(path_str: str, window_size: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    arr = load_sim_array(path_str)
    n = (len(arr) // window_size) * window_size
    ws = [arr[i : i + window_size] for i in range(0, n, window_size)]
    sp = max(1, int(len(ws) * 0.3))
    return ws[:sp], ws[sp:]


@st.cache_resource
def get_tables_and_ratios(path_str: str, window_size: int, ks: int, kr: int, rpm_mode: str, rpm_q_step: int):
    train_ws, _ = split_windows(path_str, window_size)
    ratios = fit_gear_ratios(train_ws)
    cfg = SimV2Config(
        k_speed=ks,
        k_rpm=kr,
        seq_len=window_size,
        rpm_mode=rpm_mode,
        rpm_q_step=rpm_q_step,
    )
    return fit_sim_v2_tables(train_ws, cfg, gear_ratios=ratios), ratios


# --- Dataset Selection & Missing Data Guard ---
available_csvs = sorted(CSV_DIR.glob("*.csv")) if CSV_DIR.exists() else []
if not available_csvs:
    st.title("Telemetry Compressor v2 (100 Hz)")
    st.error(f"No CSV datasets found in `{CSV_DIR}`.")
    st.code("pip install datasets\npython download_zandvoort.py\npython download_spa.py", language="bash")
    st.stop()

st.sidebar.header("v2 Sim Telemetry (100 Hz)")
default_csv_idx = next((i for i, p in enumerate(available_csvs) if "spa" in p.name.lower()), 0)
CSV_PATH = st.sidebar.selectbox(
    "Dataset",
    available_csvs,
    index=default_csv_idx,
    format_func=lambda p: p.stem.replace("_", " ").title(),
)
dataset_label = CSV_PATH.stem.replace("_", " ").title()

# --- Sidebar Controls ---
preset = st.sidebar.selectbox(
    "Preset",
    [
        "GR-Delta1 Balanced (1.28s, ±40 RPM)",
        "GR-Delta1 High CR (2.56s, ±40 RPM)",
        "GR-Delta1 ±5 RPM (1.28s, q=10)",
        "GR-Delta1 Ultra (±10 RPM, 6-bit)",
        "Custom",
    ],
    index=0,
)

if preset == "GR-Delta1 Balanced (1.28s, ±40 RPM)":
    seq_len, k_speed, k_rpm, t_bits, b_bits, rpm_mode, rpm_q_step = 128, 14, 52, 5, 5, RPM_MODE_GR_D1, 80
elif preset == "GR-Delta1 High CR (2.56s, ±40 RPM)":
    seq_len, k_speed, k_rpm, t_bits, b_bits, rpm_mode, rpm_q_step = 256, 14, 52, 5, 5, RPM_MODE_GR_D1, 80
elif preset == "GR-Delta1 ±5 RPM (1.28s, q=10)":
    seq_len, k_speed, k_rpm, t_bits, b_bits, rpm_mode, rpm_q_step = 128, 14, 52, 5, 5, RPM_MODE_GR_D1, 10
elif preset == "GR-Delta1 Ultra (±10 RPM, 6-bit)":
    seq_len, k_speed, k_rpm, t_bits, b_bits, rpm_mode, rpm_q_step = 128, 14, 52, 6, 6, RPM_MODE_GR_D1, 20
else:
    seq_len = st.sidebar.radio("Window Length L", [128, 256], format_func=lambda x: f"{x} ({x/SAMPLE_RATE_HZ:.2f}s)")
    k_speed = st.sidebar.slider("Speed DCT modes (K)", 4, 32, 14, step=2)
    rpm_mode_label = st.sidebar.radio(
        "RPM Codec",
        ["GR-Delta1 4ctx (Zero Ringing)", "D1+rANS (Zero Ringing)", "JPEG-DCT+rANS (Legacy)"],
        index=0,
    )
    if rpm_mode_label.startswith("GR"):
        rpm_mode = RPM_MODE_GR_D1
    elif rpm_mode_label.startswith("D1"):
        rpm_mode = RPM_MODE_D1
    else:
        rpm_mode = RPM_MODE_DCT
    if rpm_mode in (RPM_MODE_GR_D1, RPM_MODE_D1):
        rpm_q_step = st.sidebar.select_slider(
            "RPM q_step (MaxErr ≤ q/2)",
            options=[10, 20, 40, 60, 80, 100, 120, 140],
            value=80,
        )
        k_rpm = 52
    else:
        k_rpm = st.sidebar.slider("RPM DCT modes (K)", 8, 64, 52, step=4)
        rpm_q_step = 80
    t_bits = st.sidebar.slider("Throttle 3-State partial bits", 4, 7, 5)
    b_bits = st.sidebar.slider("Brake 3-State partial bits", 4, 7, 5)

compare_dct_rpm = st.sidebar.checkbox(
    "Overlay legacy JPEG-DCT K=52 RPM",
    value=(rpm_mode in (RPM_MODE_GR_D1, RPM_MODE_D1)),
)
show_error = st.sidebar.checkbox("Plot reconstruction error instead", value=False)

cfg = SimV2Config(
    k_speed=k_speed,
    k_rpm=k_rpm,
    throttle_bits=t_bits,
    brake_bits=b_bits,
    seq_len=seq_len,
    rpm_mode=rpm_mode,
    rpm_q_step=rpm_q_step,
)
train_ws, test_ws = split_windows(str(CSV_PATH), seq_len)
tables, gear_ratios = get_tables_and_ratios(str(CSV_PATH), seq_len, k_speed, k_rpm, rpm_mode, rpm_q_step)

orig_fp32_bytes = seq_len * len(CHANNELS) * 4
orig_int8_bytes = seq_len * len(CHANNELS) * 1

if rpm_mode == RPM_MODE_GR_D1:
    rpm_badge = f"`GR-Delta1 (4ctx) q={rpm_q_step}` (`RPM`, max err ≤ `{rpm_q_step // 2}`)"
elif rpm_mode == RPM_MODE_D1:
    rpm_badge = f"`D1+rANS q={rpm_q_step}` (`RPM`, max err ≤ `{rpm_q_step // 2}`)"
else:
    rpm_badge = f"`JPEG-DCT K={k_rpm}+rANS` (`RPM`)"
st.title("Telemetry Compressor v2 — 100 Hz Sim Edition")
st.markdown(
    f"**Assetto Corsa · {dataset_label} (`100 Hz` synced physics)**  \n"
    f"`JPEG-DCT+rANS` (`Speed`) · {rpm_badge} · **`3-State n-bit`** (`Throttle`, continuous `Brake`) · "
    "`Change-Point Events` (`nGear`)"
)

tab1, tab2, tab3, tab4 = st.tabs([
    "Signal Reconstruction",
    "Core Metrics",
    "Trail-Braking & Pedals Zoom",
    "Rate–Distortion Sweep",
])


# Default to a window with active braking so Tab 1 & Tab 3 look great immediately
@st.cache_data
def find_best_brake_window(path_str: str, window_size: int) -> int:
    _, te = split_windows(path_str, window_size)
    b_i = CHANNELS.index("Brake")
    scores = [float(np.sum((w[:, b_i] > 0.02) & (w[:, b_i] < 0.98))) for w in te]
    return int(np.argmax(scores)) if scores else 0


best_idx = find_best_brake_window(str(CSV_PATH), seq_len)

# --- TAB 1: Signal Reconstruction ---
with tab1:
    st.header("Interactive 100 Hz Reconstruction")
    win_idx = st.slider(
        f"Test Window (held-out laps, {seq_len/SAMPLE_RATE_HZ:.2f}s each)",
        0,
        len(test_ws) - 1,
        best_idx,
    )
    window = test_ws[win_idx]

    t0 = time.perf_counter()
    payload = encode_sim_v2(window, tables, cfg, gear_ratios=gear_ratios)
    enc_ms = (time.perf_counter() - t0) * 1000.0
    recon = decode_sim_v2(payload, tables, gear_ratios=gear_ratios)

    dct_recon = None
    if compare_dct_rpm and rpm_mode in (RPM_MODE_GR_D1, RPM_MODE_D1):
        dct_cfg = SimV2Config(k_speed=k_speed, k_rpm=52, throttle_bits=t_bits, brake_bits=b_bits, seq_len=seq_len, rpm_mode=RPM_MODE_DCT)
        dct_tables, _ = get_tables_and_ratios(str(CSV_PATH), seq_len, k_speed, 52, RPM_MODE_DCT, 80)
        dct_recon = decode_sim_v2(encode_sim_v2(window, dct_tables, dct_cfg), dct_tables)

    w_bytes = len(payload)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Compressed Size", f"{w_bytes} B", f"of {orig_fp32_bytes} B FP32")
    c2.metric("CR (vs FP32)", f"{orig_fp32_bytes / w_bytes:.2f}x", f"{orig_int8_bytes / w_bytes:.2f}x vs INT8")
    c3.metric("Window Latency", f"{seq_len / SAMPLE_RATE_HZ:.2f} s", f"{seq_len} samples @ 100 Hz")
    c4.metric("Encode Time", f"{enc_ms:.3f} ms", "Single CPU")

    time_axis = np.arange(seq_len, dtype=np.float32) / SAMPLE_RATE_HZ
    fig = Figure(figsize=(14, 10.5), dpi=100, facecolor="white")
    axes = fig.subplots(len(CHANNELS), 1, sharex=True)
    for i, ch in enumerate(CHANNELS):
        if show_error:
            if ch == "RPM" and dct_recon is not None:
                err_dct = dct_recon[:, i] - window[:, i]
                axes[i].plot(
                    time_axis,
                    err_dct,
                    color="orange",
                    linewidth=1.3,
                    alpha=0.85,
                    label=f"JPEG-DCT K=52 err (Max {np.max(np.abs(err_dct)):.1f})",
                )
            err = recon[:, i] - window[:, i]
            if ch == "RPM" and rpm_mode == RPM_MODE_GR_D1:
                err_label = f"GR-Delta1 q={rpm_q_step} err (Max {np.max(np.abs(err)):.1f})"
            elif ch == "RPM" and rpm_mode == RPM_MODE_D1:
                err_label = f"D1 q={rpm_q_step} err (Max {np.max(np.abs(err)):.1f})"
            else:
                err_label = f"Error (MAE {np.mean(np.abs(err)):.3f})"
            axes[i].plot(time_axis, err, color="crimson", linewidth=1.4, label=err_label)
            axes[i].axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
        else:
            axes[i].plot(time_axis, window[:, i], color="black", linewidth=2.0, label="Original", zorder=2)
            if ch == "RPM" and dct_recon is not None:
                axes[i].plot(
                    time_axis,
                    dct_recon[:, i],
                    color="orange",
                    linestyle=":",
                    linewidth=1.6,
                    alpha=0.9,
                    label="JPEG-DCT K=52 (legacy)",
                    zorder=2,
                )
            axes[i].plot(
                time_axis,
                recon[:, i],
                color="green",
                linestyle="--",
                linewidth=1.8,
                alpha=0.92,
                label=f"v2 ({orig_fp32_bytes / w_bytes:.1f}x)",
                zorder=3,
            )
        axes[i].set_ylabel(ch)
        axes[i].legend(loc="upper right", fontsize=8, framealpha=0.9)
        axes[i].grid(True, alpha=0.3)
    axes[-1].set_xlabel("Time (seconds)")
    fig.tight_layout()
    st.pyplot(fig)


# --- TAB 2: Core Metrics ---
@st.cache_data
def compute_global_v2_gr(path_str: str, window_size: int, ks: int, kr: int, tb: int, bb: int, rpm_mode: str, rpm_q_step: int):
    _, te = split_windows(path_str, window_size)
    tabs, ratios = get_tables_and_ratios(path_str, window_size, ks, kr, rpm_mode, rpm_q_step)
    local_cfg = SimV2Config(
        k_speed=ks,
        k_rpm=kr,
        throttle_bits=tb,
        brake_bits=bb,
        seq_len=window_size,
        rpm_mode=rpm_mode,
        rpm_q_step=rpm_q_step,
    )

    sizes, enc_ts, dec_ts = [], [], []
    psnrs = {ch: [] for ch in CHANNELS}
    maes = {ch: [] for ch in CHANNELS}
    maxes = {ch: [] for ch in CHANNELS}
    corrs = {ch: [] for ch in CHANNELS}

    for w in te:
        t0 = time.perf_counter()
        p = encode_sim_v2(w, tabs, local_cfg, gear_ratios=ratios)
        enc_ts.append((time.perf_counter() - t0) * 1000.0)
        t1 = time.perf_counter()
        r = decode_sim_v2(p, tabs, gear_ratios=ratios)
        dec_ts.append((time.perf_counter() - t1) * 1000.0)
        sizes.append(len(p))
        for i, ch in enumerate(CHANNELS):
            psnrs[ch].append(calc_psnr(w[:, i], r[:, i]))
            e = np.abs(w[:, i] - r[:, i])
            maes[ch].append(float(np.mean(e)))
            maxes[ch].append(float(np.max(e)))
            corrs[ch].append(safe_pearson(w[:, i], r[:, i]))

    def mean_psnr(vals):
        fin = [v for v in vals if v != float("inf")]
        return float("inf") if not fin else float(np.mean(fin))

    avg_b = float(np.mean(sizes))
    avg_enc = float(np.mean(enc_ts))
    orig_b = window_size * len(CHANNELS) * 4
    win_per_sec = 1000.0 / avg_enc
    hours_per_sec = (win_per_sec * (window_size / SAMPLE_RATE_HZ)) / 3600.0

    return {
        "n_windows": len(te),
        "avg_bytes": avg_b,
        "cr_fp32": orig_b / avg_b,
        "cr_int8": (orig_b / 4.0) / avg_b,
        "enc_ms": avg_enc,
        "dec_ms": float(np.mean(dec_ts)),
        "hours_per_sec": hours_per_sec,
        "psnr": {ch: mean_psnr(psnrs[ch]) for ch in CHANNELS},
        "mae": {ch: float(np.mean(maes[ch])) for ch in CHANNELS},
        "max_err": {ch: float(np.mean(maxes[ch])) for ch in CHANNELS},
        "worst_err": {ch: float(np.max(maxes[ch])) for ch in CHANNELS},
        "corr": {ch: float(np.mean(corrs[ch])) for ch in CHANNELS},
    }


gm = compute_global_v2_gr(str(CSV_PATH), seq_len, k_speed, k_rpm, t_bits, b_bits, rpm_mode, rpm_q_step)

with tab2:
    st.header(f"Global Held-Out Metrics ({gm['n_windows']} test windows)")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Avg Packet Size", f"{gm['avg_bytes']:.1f} B", f"of {orig_fp32_bytes} B FP32")
    m2.metric("CR (vs FP32)", f"{gm['cr_fp32']:.2f}x", f"{gm['cr_int8']:.2f}x vs INT8")
    m3.metric("Encode / Decode", f"{gm['enc_ms']:.3f} ms", f"Decode {gm['dec_ms']:.3f} ms")
    m4.metric("Throughput", f"{gm['hours_per_sec']:.2f} hrs/s", "of 100 Hz telemetry")

    st.subheader("Per-Channel Fidelity")
    df_ch = pd.DataFrame({
        "Channel": CHANNELS,
        "PSNR": [fmt_psnr(gm["psnr"][ch]) for ch in CHANNELS],
        "MAE": [round(gm["mae"][ch], 4) for ch in CHANNELS],
        "Avg Max Error": [round(gm["max_err"][ch], 4) for ch in CHANNELS],
        "Worst Error": [round(gm["worst_err"][ch], 4) for ch in CHANNELS],
        "Pearson R": [round(gm["corr"][ch], 4) for ch in CHANNELS],
    })
    st.dataframe(df_ch, width="stretch", hide_index=True)

    st.subheader("Evolution vs v1 (FastF1 5 Hz)")
    df_evo = pd.DataFrame([
        {"Version": "v1 — CNN INT8 + Zlib (FastF1 5 Hz)", "Window Delay": "25.6 s", "Bytes / 128": "340.2 B", "CR (FP32)": "7.5x", "Encode": "0.446 ms"},
        {"Version": "v1 — rANS + 3-State 5b (FastF1 5 Hz)", "Window Delay": "25.6 s", "Bytes / 128": "135.6 B", "CR (FP32)": "18.9x", "Encode": "0.144 ms"},
        {"Version": f"v2 — Current (100 Hz, L={seq_len})", "Window Delay": f"{seq_len/SAMPLE_RATE_HZ:.2f} s", "Bytes / 128": f"{gm['avg_bytes']:.1f} B", "CR (FP32)": f"{gm['cr_fp32']:.1f}x", "Encode": f"{gm['enc_ms']:.3f} ms"},
    ])
    st.dataframe(df_evo, width="stretch", hide_index=True)


# --- TAB 3: Trail-Braking & Pedals Zoom ---
with tab3:
    st.header("Trail-Braking & Zero-Ringing Pedal Proof")
    st.markdown(
        "Compares original continuous `Brake` pedal pressure against **`v1` binary rounding** "
        "(loses trail-braking, ~`20 dB`) and **`v2` `3-State n-bit`** (`46–54 dB`, dead-flat `0%`/`100%`, zero ringing)."
    )
    w_z = test_ws[win_idx]
    r_z = decode_sim_v2(encode_sim_v2(w_z, tables, cfg, gear_ratios=gear_ratios), tables, gear_ratios=gear_ratios)
    t_ax = np.arange(seq_len, dtype=np.float32) / SAMPLE_RATE_HZ
    b_i, t_i = CHANNELS.index("Brake"), CHANNELS.index("Throttle")
    v1_brake = np.rint(np.clip(w_z[:, b_i], 0.0, 1.0))

    fig_p = Figure(figsize=(14, 6.2), dpi=100, facecolor="white")
    ax_b, ax_t = fig_p.subplots(2, 1, sharex=True)

    ax_b.plot(t_ax, w_z[:, b_i], color="black", linewidth=2.2, label="Original Brake (continuous)")
    ax_b.plot(t_ax, v1_brake, color="crimson", linestyle=":", linewidth=1.6, alpha=0.85, label="v1 Binary Brake (20 dB)")
    ax_b.plot(t_ax, r_z[:, b_i], color="green", linestyle="--", linewidth=1.9, label=f"v2 3-State {b_bits}b ({calc_psnr(w_z[:, b_i], r_z[:, b_i]):.1f} dB)")
    ax_b.set_ylabel("Brake [0–1]")
    ax_b.set_ylim(-0.05, 1.08)
    ax_b.legend(loc="upper right", fontsize=8, framealpha=0.9)
    ax_b.grid(True, alpha=0.3)

    ax_t.plot(t_ax, w_z[:, t_i], color="black", linewidth=2.2, label="Original Throttle")
    ax_t.plot(t_ax, r_z[:, t_i], color="teal", linestyle="--", linewidth=1.9, label=f"v2 3-State {t_bits}b ({calc_psnr(w_z[:, t_i], r_z[:, t_i]):.1f} dB)")
    ax_t.set_ylabel("Throttle [0–100%]")
    ax_t.set_ylim(-3, 105)
    ax_t.set_xlabel("Time (seconds)")
    ax_t.legend(loc="upper right", fontsize=8, framealpha=0.9)
    ax_t.grid(True, alpha=0.3)

    fig_p.tight_layout()
    st.pyplot(fig_p)


# --- TAB 4: Rate-Distortion Sweep ---
@st.cache_data
def compute_v2_rd_gr(path_str: str, active_rpm_mode: str):
    rows = []
    if active_rpm_mode == RPM_MODE_GR_D1:
        configs = [
            (14, 52, 100, 5, 5),
            (14, 52, 80, 5, 5),
            (14, 52, 60, 5, 5),
            (14, 52, 40, 5, 5),
            (14, 52, 20, 5, 5),
            (14, 52, 10, 5, 5),
            (14, 52, 20, 6, 6),
        ]
    elif active_rpm_mode == RPM_MODE_D1:
        configs = [
            (6, 52, 100, 5, 5),
            (8, 52, 80, 5, 5),
            (10, 52, 80, 5, 5),
            (10, 52, 60, 5, 5),
            (12, 52, 60, 5, 5),
            (16, 52, 40, 5, 5),
            (10, 52, 60, 6, 6),
        ]
    else:
        configs = [
            (6, 12, 80, 5, 5),
            (8, 16, 80, 5, 5),
            (8, 20, 80, 5, 5),
            (10, 24, 80, 5, 5),
            (12, 32, 80, 5, 5),
            (16, 52, 80, 5, 5),
            (10, 24, 80, 6, 6),
        ]
    for L in (128, 256):
        _, te = split_windows(path_str, L)
        orig_b = L * len(CHANNELS) * 4
        for ks, kr, rq, tb, bb in configs:
            tabs, ratios = get_tables_and_ratios(path_str, L, ks, kr, active_rpm_mode, rq)
            c = SimV2Config(
                k_speed=ks,
                k_rpm=kr,
                throttle_bits=tb,
                brake_bits=bb,
                seq_len=L,
                rpm_mode=active_rpm_mode,
                rpm_q_step=rq,
            )
            sz = []
            ps = {ch: [] for ch in ("Speed", "RPM", "Throttle", "Brake")}
            for w in te:
                p = encode_sim_v2(w, tabs, c, gear_ratios=ratios)
                r = decode_sim_v2(p, tabs, gear_ratios=ratios)
                sz.append(len(p))
                for ch in ps:
                    i = CHANNELS.index(ch)
                    ps[ch].append(calc_psnr(w[:, i], r[:, i]))
            ab = float(np.mean(sz))
            ch_avg = {ch: float(np.mean([v for v in ps[ch] if v != float("inf")])) for ch in ps}
            rpm_tag = f"q{rq}" if active_rpm_mode in (RPM_MODE_GR_D1, RPM_MODE_D1) else f"{kr}"
            rows.append({
                "Series": f"L={L} ({L/100:.2f}s) {'6b' if tb == 6 else '5b'}",
                "L": L,
                "Bits": tb,
                "Config": f"({ks},{rpm_tag},t{tb}b,b{bb}b)",
                "Bytes": ab,
                "CR (FP32)": orig_b / ab,
                "vs INT8": (orig_b / 4.0) / ab,
                "Speed": ch_avg["Speed"],
                "RPM": ch_avg["RPM"],
                "Throttle": ch_avg["Throttle"],
                "Brake": ch_avg["Brake"],
                "Avg PSNR": float(np.mean(list(ch_avg.values()))),
            })
    return pd.DataFrame(rows)


df_rd = compute_v2_rd_gr(str(CSV_PATH), rpm_mode)

with tab4:
    st.header(f"v2 Rate–Distortion Curve ({dataset_label})")
    st.markdown("**Upper-right is better** (higher Compression Ratio and higher average PSNR across `Speed`, `RPM`, `Throttle`, `Brake`).")

    fig_rd = Figure(figsize=(13, 5.2), dpi=100, facecolor="white")
    ax1, ax2 = fig_rd.subplots(1, 2)

    for L, col, mk in [(128, "steelblue", "o"), (256, "darkgreen", "s")]:
        sub = df_rd[(df_rd["L"] == L) & (df_rd["Bits"] == 5)].sort_values("CR (FP32)")
        ax1.plot(sub["CR (FP32)"], sub["Avg PSNR"], marker=mk, color=col, linewidth=2, label=f"L={L} ({L/100:.2f}s) · 5b pedals")
        sub6 = df_rd[(df_rd["L"] == L) & (df_rd["Bits"] == 6)]
        ax1.scatter(sub6["CR (FP32)"], sub6["Avg PSNR"], marker="*", s=130, color=col, zorder=6, label=f"L={L} · 6b pedals")
    ax1.axvline(40.0, color="gray", linestyle=":", alpha=0.5)
    ax1.set_xlabel("Compression Ratio (vs FP32)")
    ax1.set_ylabel("Avg PSNR — Spd/RPM/Thr/Brk (dB)")
    ax1.set_title("CR vs Quality (1.28s vs 2.56s Window)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8, loc="lower left", framealpha=0.9)

    sub128 = df_rd[(df_rd["L"] == 128) & (df_rd["Bits"] == 5)]
    x_pos = np.arange(len(sub128))
    ax2.plot(x_pos, sub128["Speed"], marker="o", label="Speed")
    ax2.plot(x_pos, sub128["RPM"], marker="s", label="RPM")
    ax2.plot(x_pos, sub128["Throttle"], marker="^", label="Throttle (3-State 5b)")
    ax2.plot(x_pos, sub128["Brake"], marker="D", label="Brake (3-State 5b)")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(sub128["Config"], rotation=25, ha="right", fontsize=8)
    ax2.set_ylabel("PSNR (dB)")
    ax2.set_title("Per-Channel Fidelity (L=128, 1.28s live)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8, loc="lower right", framealpha=0.9)

    fig_rd.tight_layout(pad=1.5)
    st.pyplot(fig_rd)

    st.dataframe(
        df_rd[["Series", "Config", "Bytes", "CR (FP32)", "vs INT8", "Speed", "RPM", "Throttle", "Brake", "Avg PSNR"]].round(2),
        width="stretch",
        hide_index=True,
    )
