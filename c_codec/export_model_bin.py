"""
Fit a v2 GR-Delta1 model on any telemetry CSV and export a raw ~1.7 KB TV2B .bin file
for `tv2.exe --model <out.bin>` (zero recompilation when switching cars/tracks!).

Usage:
    py c_codec/export_model_bin.py data/zandvoort_100hz.csv c_codec/zandvoort_q20.bin --q-step 20 --k-speed 14
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.sim_v2_codec import (
    RPM_MODE_GR_D1,
    SimV2Config,
    fit_gear_ratios,
    fit_sim_v2_tables,
)

MODEL_BIN_MAGIC = b"TV2B"
MODEL_BIN_VERSION = 1
MAX_GEARS = 9


def load_core_csv(path: str | Path) -> np.ndarray:
    df = pd.read_csv(path)
    spd_col = "speed_kmh" if "speed_kmh" in df.columns else "Speed"
    rpm_col = "rpms" if "rpms" in df.columns else "RPM"
    if "throttle" in df.columns:
        thr = df["throttle"].to_numpy(dtype=np.float32) * 100.0
    else:
        thr = df["Throttle"].to_numpy(dtype=np.float32)
    brk_col = "brake" if "brake" in df.columns else "Brake"
    gear_col = "gear" if "gear" in df.columns else "nGear"
    arr = np.stack(
        [
            df[spd_col].to_numpy(dtype=np.float32),
            df[rpm_col].to_numpy(dtype=np.float32),
            thr,
            df[brk_col].to_numpy(dtype=np.float32),
            df[gear_col].to_numpy(dtype=np.float32),
        ],
        axis=1,
    )
    return arr[np.all(np.isfinite(arr), axis=1)]


def main() -> None:
    ap = argparse.ArgumentParser(description="Export raw TV2B model .bin for tv2.exe --model")
    ap.add_argument("input_csv", help="CSV file to fit on")
    ap.add_argument("output_bin", help="Output .bin path")
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--k-speed", type=int, default=14)
    ap.add_argument("--q-step", type=int, default=20)
    ap.add_argument("--pedal-bits", type=int, default=5)
    ap.add_argument("--throttle-bits", type=int, default=None)
    ap.add_argument("--brake-bits", type=int, default=None)
    ap.add_argument("--mode", choices=["gr_d1", "d1"], default="gr_d1")
    ap.add_argument("--train-frac", type=float, default=0.3)
    args = ap.parse_args()

    arr = load_core_csv(args.input_csv)
    L = args.seq_len
    n = (len(arr) // L) * L
    ws = [arr[i : i + L] for i in range(0, n, L)]
    sp = max(1, int(len(ws) * args.train_frac))
    tr = ws[:sp]

    t_bits = args.throttle_bits if args.throttle_bits is not None else args.pedal_bits
    b_bits = args.brake_bits if args.brake_bits is not None else args.pedal_bits
    mode_flag = 2 if args.mode == "gr_d1" else 1

    cfg = SimV2Config(
        k_speed=args.k_speed,
        k_rpm=52,
        throttle_bits=t_bits,
        brake_bits=b_bits,
        seq_len=L,
        rpm_mode=args.mode,
        rpm_q_step=args.q_step,
    )
    ratios = fit_gear_ratios(tr)
    tabs = fit_sim_v2_tables(tr, cfg, gear_ratios=ratios)

    buf = bytearray()
    buf.extend(MODEL_BIN_MAGIC)
    buf.extend(struct.pack("<BHBBBBBB", MODEL_BIN_VERSION, cfg.seq_len, cfg.k_speed, cfg.k_rpm, cfg.throttle_bits, cfg.brake_bits, mode_flag, cfg.rpm_q_step))
    for g in range(MAX_GEARS):
        buf.extend(struct.pack("<d", float(ratios.get(g, 0.0))))
    for g in range(MAX_GEARS):
        buf.extend(struct.pack("<B", 1 if g in ratios else 0))
    buf.extend(struct.pack("<B", len(tabs)))
    for key in sorted(tabs):
        freq = np.asarray(tabs[key].freq, dtype=np.uint16)
        buf.extend(struct.pack("<bH", int(key), len(freq)))
        buf.extend(freq.tobytes())

    out_path = Path(args.output_bin)
    out_path.write_bytes(bytes(buf))
    print(f"Wrote {out_path} ({len(buf):,} B) | fit on {len(tr)} windows | ratios={ {k: round(v, 2) for k, v in ratios.items()} }")


if __name__ == "__main__":
    main()
