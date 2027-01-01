"""
Export a fitted Python v2 GR-Delta1 model + 3 real test windows to C99 headers:
  - c_codec/sim_v2_model.h   (const flash tables, ~1.6 KB data!)
  - c_codec/test_vectors.h   (real Zandvoort windows + Python-encoded bytes for bit-exact parity check)

Usage (from repo root):
    py c_codec/export_model_header.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.sim_v2_codec import (
    RPM_GR_TABLE_KEYS,
    RPM_MODE_GR_D1,
    SimV2Config,
    decode_sim_v2,
    encode_sim_v2,
    fit_gear_ratios,
    fit_sim_v2_tables,
)


def fmt_u16_arr(name: str, arr: np.ndarray) -> str:
    vals = ", ".join(str(int(v)) for v in arr)
    return f"static const uint16_t {name}[{len(arr)}] = {{{vals}}};\n"


def fmt_f32_arr(name: str, arr: np.ndarray) -> str:
    vals = ", ".join(f"{float(v):.6f}f" for v in arr)
    return f"static const float {name}[{len(arr)}] = {{{vals}}};\n"


def fmt_u8_arr(name: str, data: bytes) -> str:
    vals = ", ".join(f"0x{b:02X}" for b in data)
    return f"static const uint8_t {name}[{len(data)}] = {{{vals}}};\n"


def main() -> None:
    df = pd.read_csv(ROOT / "data" / "zandvoort_100hz.csv")
    arr = np.stack(
        [df["speed_kmh"], df["rpms"], df["throttle"] * 100.0, df["brake"], df["gear"]],
        axis=1,
    ).astype(np.float32)
    arr = arr[np.all(np.isfinite(arr), axis=1)]
    L = 128
    ws = [arr[i : i + L] for i in range(0, (len(arr) // L) * L, L)]
    sp = int(len(ws) * 0.3)
    tr, te = ws[:sp], ws[sp:]

    cfg = SimV2Config(k_speed=14, k_rpm=52, throttle_bits=5, brake_bits=5, seq_len=L, rpm_mode=RPM_MODE_GR_D1, rpm_q_step=20)
    ratios = fit_gear_ratios(tr)
    tabs = fit_sim_v2_tables(tr, cfg, gear_ratios=ratios)

    # Generate sim_v2_model.h
    lines = [
        "#ifndef SIM_V2_MODEL_H\n#define SIM_V2_MODEL_H\n\n",
        '#include "sim_v2_codec.h"\n\n',
        fmt_u16_arr("TV2_FREQ_DCT8", tabs[8].freq),
        fmt_u16_arr("TV2_CUM_DCT8", tabs[8].cum),
        fmt_u16_arr("TV2_FREQ_DCT5", tabs[5].freq),
        fmt_u16_arr("TV2_CUM_DCT5", tabs[5].cum),
    ]
    for ci, tk in enumerate(RPM_GR_TABLE_KEYS):
        lines.append(fmt_u16_arr(f"TV2_FREQ_GR{ci}", tabs[tk].freq))
        lines.append(fmt_u16_arr(f"TV2_CUM_GR{ci}", tabs[tk].cum))

    r_vals = [f"{ratios.get(g, 0.0):.12f}" for g in range(9)]
    r_valid = ["1" if g in ratios else "0" for g in range(9)]

    lines.append(
        "\nstatic const tv2_model_t TV2_DEFAULT_MODEL = {\n"
        f"    .seq_len = {cfg.seq_len},\n"
        f"    .k_speed = {cfg.k_speed},\n"
        f"    .k_rpm = {cfg.k_rpm},\n"
        f"    .throttle_bits = {cfg.throttle_bits},\n"
        f"    .brake_bits = {cfg.brake_bits},\n"
        "    .rpm_flags = TV2_FLAG_RPM_GR_D1,\n"
        f"    .rpm_q_step = {cfg.rpm_q_step},\n"
        f"    .gear_ratio = {{{', '.join(r_vals)}}},\n"
        f"    .gear_valid = {{{', '.join(r_valid)}}},\n"
        f"    .tab_dct_8b = {{ TV2_FREQ_DCT8, TV2_CUM_DCT8, {len(tabs[8].freq)} }},\n"
        f"    .tab_dct_5b = {{ TV2_FREQ_DCT5, TV2_CUM_DCT5, {len(tabs[5].freq)} }},\n"
        "    .tab_dct_3b = { NULL, NULL, 0 },\n"
        "    .tab_d1     = { NULL, NULL, 0 },\n"
        "    .tab_gr = {\n"
    )
    for ci, tk in enumerate(RPM_GR_TABLE_KEYS):
        lines.append(f"        {{ TV2_FREQ_GR{ci}, TV2_CUM_GR{ci}, {len(tabs[tk].freq)} }},\n")
    lines.append("    },\n};\n\n#endif /* SIM_V2_MODEL_H */\n")

    model_path = ROOT / "c_codec" / "sim_v2_model.h"
    model_path.write_text("".join(lines), encoding="utf-8")

    # Export 3 diverse real test windows (steady, heavy brake/shift, worst)
    b_scores = [int(np.sum((w[:, 3] > 0.02) & (w[:, 3] < 0.98))) for w in te]
    picks = [0, int(np.argmax(b_scores)), 282]
    tv = [
        "#ifndef TEST_VECTORS_H\n#define TEST_VECTORS_H\n\n",
        "#include <stdint.h>\n\n",
        f"#define TV2_N_TEST_VECTORS {len(picks)}\n\n",
    ]
    for vi, idx in enumerate(picks):
        w = te[idx]
        p = encode_sim_v2(w, tabs, cfg, gear_ratios=ratios)
        r = decode_sim_v2(p, tabs, gear_ratios=ratios)
        tv.append(fmt_f32_arr(f"TV{vi}_SPD", w[:, 0]))
        tv.append(fmt_f32_arr(f"TV{vi}_RPM", w[:, 1]))
        tv.append(fmt_f32_arr(f"TV{vi}_THR", w[:, 2]))
        tv.append(fmt_f32_arr(f"TV{vi}_BRK", w[:, 3]))
        tv.append(fmt_f32_arr(f"TV{vi}_GEAR", w[:, 4]))
        tv.append(fmt_u8_arr(f"TV{vi}_PY_BYTES", p))
        tv.append(fmt_f32_arr(f"TV{vi}_PY_REC_RPM", r[:, 1]))
        tv.append("\n")
    tv.append("#endif /* TEST_VECTORS_H */\n")
    vec_path = ROOT / "c_codec" / "test_vectors.h"
    vec_path.write_text("".join(tv), encoding="utf-8")

    print(f"Wrote {model_path.name} ({model_path.stat().st_size:,} B) and {vec_path.name} ({vec_path.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
