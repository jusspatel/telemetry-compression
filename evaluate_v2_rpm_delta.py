"""
Compare JPEG-DCT K=52 + rANS vs Closed-Loop Delta (D1) & Linear Predictor (D2) + rANS
for 100 Hz Zandvoort RPM (eliminates Gibbs ringing with a hard MaxErr <= q_step/2 bound).
"""

from __future__ import annotations

import math
import struct
import time

import numpy as np
import pandas as pd

from src.rans_jpeg_codec import RANSTable, _quantize_channel_banded, rans_decode, rans_encode
from src.sim_v2_codec import SimV2Config, decode_sim_v2, encode_sim_v2, fit_sim_v2_tables


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a - b) ** 2))
    return float("inf") if mse == 0.0 else 20.0 * math.log10(float(np.max(a) - np.min(a)) or 1.0) - 10.0 * math.log10(mse)


def run_delta(tr: list[np.ndarray], te: list[np.ndarray], q_step: int, max_sym: int = 25, use_d2: bool = False) -> None:
    def enc_syms(rpm: np.ndarray):
        syms, esc = [], []
        prev = float(np.float16(rpm[0]))
        prev2 = prev
        for i in range(1, len(rpm)):
            pred = (2.0 * prev - prev2) if (use_d2 and i >= 2) else prev
            diff = float(rpm[i]) - pred
            k = int(round(diff / q_step))
            if -max_sym <= k <= max_sym:
                syms.append(k + max_sym)
                cur = pred + k * q_step
            else:
                syms.append(2 * max_sym + 1)  # escape token
                val16 = float(np.float16(rpm[i]))
                esc.append(val16)
                cur = val16
            prev2, prev = prev, cur
        return syms, esc

    counts = np.ones(2 * max_sym + 2, dtype=np.int64)
    for w in tr:
        sy, _ = enc_syms(w[:, 1])
        for s in sy:
            counts[s] += 1
    tab = RANSTable(counts)

    sz, ps, maes, maxs, ts = [], [], [], [], []
    for w in te:
        rpm = w[:, 1]
        t0 = time.perf_counter()
        sy, esc = enc_syms(rpm)
        rb = rans_encode([(s, tab) for s in sy])
        payload = struct.pack("<e", float(np.float16(rpm[0]))) + rb + struct.pack(f"<{len(esc)}e", *esc)
        ts.append((time.perf_counter() - t0) * 1000.0)

        d_sy = rans_decode(rb, [tab] * (len(rpm) - 1))
        rec = np.empty_like(rpm)
        rec[0] = float(np.float16(rpm[0]))
        e_i = 0
        for i in range(1, len(rpm)):
            pred = (2.0 * rec[i - 1] - rec[i - 2]) if (use_d2 and i >= 2) else rec[i - 1]
            s = d_sy[i - 1]
            if s == 2 * max_sym + 1:
                rec[i] = esc[e_i]
                e_i += 1
            else:
                rec[i] = pred + (s - max_sym) * q_step

        e = np.abs(rpm - rec)
        sz.append(len(payload))
        ps.append(psnr(rpm, rec))
        maes.append(float(np.mean(e)))
        maxs.append(float(np.max(e)))

    kind = "D2" if use_d2 else "D1"
    label = f"{kind}+rANS q={q_step:3d}"
    print(
        f"{label:<18} | {np.mean(sz):5.1f} B | {np.mean(ps):6.2f} dB | "
        f"MAE {np.mean(maes):5.1f} | MaxErr {np.mean(maxs):5.1f} | worst {np.max(maxs):5.1f} | {np.mean(ts):.3f} ms"
    )


def main() -> None:
    df = pd.read_csv("data/zandvoort_100hz.csv")
    arr = np.stack(
        [df["speed_kmh"], df["rpms"], df["throttle"] * 100.0, df["brake"], df["gear"]],
        axis=1,
    ).astype(np.float32)
    arr = arr[np.all(np.isfinite(arr), axis=1)]
    ws = [arr[i : i + 128] for i in range(0, (len(arr) // 128) * 128, 128)]
    tr, te = ws[: int(len(ws) * 0.3)], ws[int(len(ws) * 0.3) :]

    cfg = SimV2Config(10, 52, 5, 5, 128)
    tabs = fit_sim_v2_tables(tr, cfg)
    bs, ps, ms, xs = [], [], [], []
    for w in te:
        _, sc, sy = _quantize_channel_banded(w[:, 1], 52, cfg.bands_rpm)
        bs.append(3 + 2 * len(sc) + len(rans_encode([(s, tabs[nb]) for s, nb in sy])))
        rec = decode_sim_v2(encode_sim_v2(w, tabs, cfg), tabs)[:, 1]
        e = np.abs(w[:, 1] - rec)
        ps.append(psnr(w[:, 1], rec))
        ms.append(float(np.mean(e)))
        xs.append(float(np.max(e)))

    print(f"100 Hz Zandvoort RPM ({len(te)} test windows, L=128 = 1.28s)")
    print("=" * 94)
    print(f"{'JPEG-DCT52+rANS':<18} | {np.mean(bs):5.1f} B | {np.mean(ps):6.2f} dB | MAE {np.mean(ms):5.1f} | MaxErr {np.mean(xs):5.1f} | worst {np.max(xs):5.1f}")
    print("-" * 94)
    for q in [20, 40, 60, 80, 100]:
        run_delta(tr, te, q, max_sym=25, use_d2=False)
    print("-" * 94)
    for q in [20, 40, 60, 80, 100]:
        run_delta(tr, te, q, max_sym=25, use_d2=True)
    print("=" * 94)


if __name__ == "__main__":
    main()
