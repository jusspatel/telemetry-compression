"""
Benchmark v2 GR-Delta1 codec against industry-standard telemetry baselines
on 100 Hz Assetto Corsa Zandvoort (held-out 70% test laps, L=128 = 1.28s, 2560 B FP32).

Baselines included (all roundtrip-verified):
  1. Zlib (level 6, columnar)                         [lossless FP32]
  2. Zstd (level 3 & 19, interleaved / columnar)      [lossless FP32]
  3. Zstd + Byte-Shuffle (Blosc-style exponent split) [lossless FP32]
  4. Zstd + Trained Dictionary (same 30% train split) [lossless FP32]
  5. Facebook Gorilla XOR (Pelkonen et al., VLDB '15) [lossless FP32, per-column]
  6. Zstd on simple lossy-quantized telemetry (5-ch)  [lossy apples-to-apples check]
  7. Zstd on simple delta-quantized telemetry (5-ch)  [lossy apples-to-apples check]
  8. Our v2 GR-Delta1 (q=80, q=20, q=10)              [lossy, zero-ringing, hard MaxErr]
"""

from __future__ import annotations

import math
import struct
import time
import zlib

import numpy as np
import pandas as pd
import zstandard as zstd

from src.config import CHANNELS
from src.jpeg_dct_codec import _BitReader, _BitWriter
from src.sim_v2_codec import (
    RPM_MODE_GR_D1,
    SimV2Config,
    decode_sim_v2,
    encode_sim_v2,
    fit_gear_ratios,
    fit_sim_v2_tables,
)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a - b) ** 2))
    if mse == 0.0:
        return float("inf")
    rng = float(np.max(a) - np.min(a)) or 1.0
    return 20.0 * math.log10(rng) - 10.0 * math.log10(mse)


def byte_shuffle_f32(arr: np.ndarray) -> bytes:
    """Blosc-style byte transpose: group all MSB/exponent/mantissa bytes together."""
    raw = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint8).reshape(-1, 4)
    return raw.T.tobytes()


def byte_unshuffle_f32(data: bytes, shape: tuple[int, ...]) -> np.ndarray:
    n = int(np.prod(shape))
    raw = np.frombuffer(data, dtype=np.uint8).reshape(4, n).T.copy()
    return raw.view(np.float32).reshape(shape)


def gorilla_encode_col_f32(col: np.ndarray) -> bytes:
    """
    Facebook Gorilla XOR floating-point encoder (Pelkonen et al., VLDB 2015) adapted to FP32.
      - First value: raw 32 bits
      - xor == 0   : '0' (1 bit)
      - xor != 0   : '1' + ('0' + meaningful bits if fits inside previous zero window,
                             else '1' + 5-bit leading_zeros + 5-bit (meaningful_len - 1) + bits)
    """
    u32 = np.ascontiguousarray(col, dtype=np.float32).view(np.uint32)
    bw = _BitWriter()
    prev = int(u32[0])
    bw.write(prev, 32)
    prev_lead = -1
    prev_trail = 0

    for i in range(1, len(u32)):
        cur = int(u32[i])
        x = prev ^ cur
        if x == 0:
            bw.write(0, 1)
        else:
            bw.write(1, 1)
            lead = 32 - x.bit_length()
            if lead >= 31:
                lead = 31
            # Count trailing zeros
            trail = (x & -x).bit_length() - 1
            if prev_lead != -1 and lead >= prev_lead and trail >= prev_trail:
                bw.write(0, 1)
                mlen = 32 - prev_lead - prev_trail
                bw.write((x >> prev_trail) & ((1 << mlen) - 1), mlen)
            else:
                bw.write(1, 1)
                # Cap leading zeros at 31 (5 bits)
                mlen = 32 - lead - trail
                if mlen == 0:
                    mlen = 1
                    trail = 31 - lead
                bw.write(lead, 5)
                bw.write(mlen - 1, 5)
                bw.write((x >> trail) & ((1 << mlen) - 1), mlen)
                prev_lead = lead
                prev_trail = trail
        prev = cur
    return bw.finish()


def gorilla_decode_col_f32(data: bytes, n: int) -> np.ndarray:
    br = _BitReader(data)
    out = np.empty(n, dtype=np.uint32)
    prev = br.read(32)
    out[0] = prev
    prev_lead = -1
    prev_trail = 0

    for i in range(1, n):
        ctrl = br.read(1)
        if ctrl == 0:
            cur = prev
        else:
            ctrl2 = br.read(1)
            if ctrl2 == 0:
                mlen = 32 - prev_lead - prev_trail
                val = br.read(mlen)
                cur = prev ^ (val << prev_trail)
            else:
                lead = br.read(5)
                mlen = br.read(5) + 1
                trail = 32 - lead - mlen
                val = br.read(mlen)
                cur = prev ^ (val << trail)
                prev_lead = lead
                prev_trail = trail
        out[i] = cur
        prev = cur
    return out.view(np.float32)


def gorilla_encode_window(w: np.ndarray) -> bytes:
    """Pack 5 independent FP32 Gorilla column streams with 2-byte lengths."""
    chunks = [gorilla_encode_col_f32(w[:, c]) for c in range(w.shape[1])]
    header = struct.pack(f"<{len(chunks)}H", *(len(c) for c in chunks))
    return header + b"".join(chunks)


def gorilla_decode_window(payload: bytes, seq_len: int, n_cols: int = 5) -> np.ndarray:
    lens = struct.unpack_from(f"<{n_cols}H", payload, 0)
    off = 2 * n_cols
    out = np.empty((seq_len, n_cols), dtype=np.float32)
    for c, ln in enumerate(lens):
        out[:, c] = gorilla_decode_col_f32(payload[off : off + ln], seq_len)
        off += ln
    return out


def quantize_simple(w: np.ndarray, rpm_step: int, delta: bool = False) -> bytes:
    """
    Simple general-purpose uniform quantization to test Zstd fairly at similar fidelity:
      - Speed    : round(spd * 5)         -> int16 (0.2 km/h step, +-0.1 km/h)
      - RPM      : round(rpm / rpm_step)  -> int16 (+-rpm_step/2 max error)
      - Throttle : round(thr / 100 * 31)  -> uint8 (5-bit equivalent)
      - Brake    : round(brk * 31)        -> uint8 (5-bit equivalent)
      - nGear    : int8                   -> lossless
    Columnar layout (and optional first-order delta per column) before Zstd.
    """
    spd = np.rint(w[:, 0] * 5.0).astype(np.int16)
    rpm = np.rint(w[:, 1] / float(rpm_step)).astype(np.int16)
    thr = np.rint(np.clip(w[:, 2], 0.0, 100.0) / 100.0 * 31.0).astype(np.uint8)
    brk = np.rint(np.clip(w[:, 3], 0.0, 1.0) * 31.0).astype(np.uint8)
    gear = np.rint(w[:, 4]).astype(np.int8)
    if delta:
        spd_d = np.empty_like(spd); spd_d[0] = spd[0]; spd_d[1:] = spd[1:] - spd[:-1]
        rpm_d = np.empty_like(rpm); rpm_d[0] = rpm[0]; rpm_d[1:] = rpm[1:] - rpm[:-1]
        thr_d = np.empty_like(thr, dtype=np.int8); thr_d[0] = thr[0]; thr_d[1:] = thr[1:].astype(np.int8) - thr[:-1].astype(np.int8)
        brk_d = np.empty_like(brk, dtype=np.int8); brk_d[0] = brk[0]; brk_d[1:] = brk[1:].astype(np.int8) - brk[:-1].astype(np.int8)
        gear_d = np.empty_like(gear); gear_d[0] = gear[0]; gear_d[1:] = gear[1:] - gear[:-1]
        return spd_d.tobytes() + rpm_d.tobytes() + thr_d.tobytes() + brk_d.tobytes() + gear_d.tobytes()
    return spd.tobytes() + rpm.tobytes() + thr.tobytes() + brk.tobytes() + gear.tobytes()


def dequantize_simple(raw: bytes, L: int, rpm_step: int, delta: bool = False) -> np.ndarray:
    off = 0
    spd_q = np.frombuffer(raw, dtype=np.int16, count=L, offset=off).copy(); off += 2 * L
    rpm_q = np.frombuffer(raw, dtype=np.int16, count=L, offset=off).copy(); off += 2 * L
    if delta:
        thr_q = np.frombuffer(raw, dtype=np.int8, count=L, offset=off).copy(); off += L
        brk_q = np.frombuffer(raw, dtype=np.int8, count=L, offset=off).copy(); off += L
        gear_q = np.frombuffer(raw, dtype=np.int8, count=L, offset=off).copy()
        spd_q = np.cumsum(spd_q, dtype=np.int32).astype(np.float32)
        rpm_q = np.cumsum(rpm_q, dtype=np.int32).astype(np.float32)
        thr_q = np.cumsum(thr_q, dtype=np.int32).astype(np.float32)
        brk_q = np.cumsum(brk_q, dtype=np.int32).astype(np.float32)
        gear_q = np.cumsum(gear_q, dtype=np.int32).astype(np.float32)
    else:
        thr_q = np.frombuffer(raw, dtype=np.uint8, count=L, offset=off).astype(np.float32); off += L
        brk_q = np.frombuffer(raw, dtype=np.uint8, count=L, offset=off).astype(np.float32); off += L
        gear_q = np.frombuffer(raw, dtype=np.int8, count=L, offset=off).astype(np.float32)
    return np.stack([
        spd_q / 5.0,
        rpm_q * float(rpm_step),
        thr_q / 31.0 * 100.0,
        brk_q / 31.0,
        gear_q,
    ], axis=1).astype(np.float32)


def report(name: str, sizes: list[int], enc_ts: list[float], dec_ts: list[float],
           rpm_ps: str, rpm_worst: str, spd_ps: str, thr_ps: str, brk_ps: str, gear_str: str,
           orig_b: int = 2560) -> None:
    avg_b = float(np.mean(sizes))
    p5_cr = orig_b / float(np.percentile(sizes, 95))
    print(
        f"{name:<32} | {avg_b:6.1f} | {orig_b/avg_b:5.1f}x | {p5_cr:4.1f}x | "
        f"{spd_ps:>6} | {rpm_ps:>6} | {rpm_worst:>6} | {thr_ps:>6} | {brk_ps:>6} | {gear_str:>4} | "
        f"{np.mean(enc_ts):5.3f} | {np.mean(dec_ts):5.3f}"
    )


def main() -> None:
    df = pd.read_csv("data/zandvoort_100hz.csv")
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
    arr = arr[np.all(np.isfinite(arr), axis=1)]

    L = 128
    n = (len(arr) // L) * L
    ws = [arr[i : i + L] for i in range(0, n, L)]
    sp = int(len(ws) * 0.3)
    tr, te = ws[:sp], ws[sp:]
    orig_b = L * 5 * 4

    print(f"100 Hz Zandvoort | {len(tr)} train / {len(te)} test windows | L={L} (1.28s, {orig_b} B FP32 / 640 B INT8)")
    print("=" * 126)
    print(
        f"{'Codec':<32} | {'Bytes':>6} | {'CR':>6} | {'p5 CR':>5} | "
        f"{'Spd':>6} | {'RPM':>6} | {'RPMmx':>6} | {'Thr':>6} | {'Brk':>6} | {'Gear':>4} | {'Enc':>5} | {'Dec':>5}"
    )
    print("-" * 126)

    def bench_lossless(name: str, enc_fn, dec_fn) -> None:
        sz, et, dt = [], [], []
        for w in te:
            t0 = time.perf_counter()
            p = enc_fn(w)
            et.append((time.perf_counter() - t0) * 1000.0)
            t1 = time.perf_counter()
            r = dec_fn(p)
            dt.append((time.perf_counter() - t1) * 1000.0)
            assert np.array_equal(w, r), f"Lossless mismatch in {name}"
            sz.append(len(p))
        report(name, sz, et, dt, "inf", "0.0", "inf", "inf", "inf", "inf", orig_b)

    # 1. Zlib columnar
    bench_lossless(
        "Zlib-6 (columnar, FP32)",
        lambda w: zlib.compress(w.T.tobytes(), level=6),
        lambda p: np.frombuffer(zlib.decompress(p), dtype=np.float32).reshape(5, L).T,
    )

    # 2. Zstd interleaved & columnar
    zc3 = zstd.ZstdCompressor(level=3)
    zd3 = zstd.ZstdDecompressor()
    bench_lossless(
        "Zstd-3 (interleaved, FP32)",
        lambda w: zc3.compress(w.tobytes()),
        lambda p: np.frombuffer(zd3.decompress(p), dtype=np.float32).reshape(L, 5),
    )
    bench_lossless(
        "Zstd-3 (columnar, FP32)",
        lambda w: zc3.compress(w.T.tobytes()),
        lambda p: np.frombuffer(zd3.decompress(p), dtype=np.float32).reshape(5, L).T,
    )
    zc19 = zstd.ZstdCompressor(level=19)
    bench_lossless(
        "Zstd-19 (columnar, FP32)",
        lambda w: zc19.compress(w.T.tobytes()),
        lambda p: np.frombuffer(zd3.decompress(p), dtype=np.float32).reshape(5, L).T,
    )

    # 3. Zstd + Byte-Shuffle (Blosc-style exponent grouping)
    bench_lossless(
        "Zstd-3 + ByteShuffle (FP32)",
        lambda w: zc3.compress(byte_shuffle_f32(w.T)),
        lambda p: byte_unshuffle_f32(zd3.decompress(p), (5, L)).T,
    )

    # 4. Zstd + Trained Dictionary (same 30% train split, byte-shuffled)
    tr_samples = [byte_shuffle_f32(w.T) for w in tr]
    zdict = zstd.train_dictionary(dict_size=16384, samples=tr_samples)
    zc_dict = zstd.ZstdCompressor(level=3, dict_data=zdict)
    zd_dict = zstd.ZstdDecompressor(dict_data=zdict)
    bench_lossless(
        "Zstd-3 + Dict + Shuffle (FP32)",
        lambda w: zc_dict.compress(byte_shuffle_f32(w.T)),
        lambda p: byte_unshuffle_f32(zd_dict.decompress(p), (5, L)).T,
    )

    # 5. Facebook Gorilla XOR (Pelkonen et al., VLDB 2015)
    bench_lossless(
        "Gorilla XOR (columnar, FP32)",
        gorilla_encode_window,
        lambda p: gorilla_decode_window(p, L, 5),
    )

    print("-" * 126)

    def bench_lossy_zstd(name: str, rpm_step: int, delta: bool, use_dict: bool = False) -> None:
        if use_dict:
            dsamp = [quantize_simple(w, rpm_step, delta=delta) for w in tr]
            qd = zstd.train_dictionary(dict_size=8192, samples=dsamp)
            zc = zstd.ZstdCompressor(level=3, dict_data=qd)
            zd = zstd.ZstdDecompressor(dict_data=qd)
        else:
            zc = zc3
            zd = zd3
        sz, et, dt = [], [], []
        ps = {c: [] for c in CHANNELS}
        rpm_mx = []
        for w in te:
            t0 = time.perf_counter()
            p = zc.compress(quantize_simple(w, rpm_step, delta=delta))
            et.append((time.perf_counter() - t0) * 1000.0)
            t1 = time.perf_counter()
            r = dequantize_simple(zd.decompress(p), L, rpm_step, delta=delta)
            dt.append((time.perf_counter() - t1) * 1000.0)
            assert np.array_equal(w[:, 4], r[:, 4])
            sz.append(len(p))
            for i, c in enumerate(CHANNELS):
                ps[c].append(psnr(w[:, i], r[:, i]))
            rpm_mx.append(float(np.max(np.abs(w[:, 1] - r[:, 1]))))
        def f(vals):
            fin = [v for v in vals if v != float("inf")]
            return "inf" if not fin else f"{np.mean(fin):.2f}"
        report(name, sz, et, dt, f(ps["RPM"]), f"{np.max(rpm_mx):.1f}", f(ps["Speed"]), f(ps["Throttle"]), f(ps["Brake"]), "inf", orig_b)

    # 6 & 7. Lossy Zstd apples-to-apples (same uniform precision targets!)
    bench_lossy_zstd("Zstd-3 Quant (q=80, 5b ped)", 80, delta=False)
    bench_lossy_zstd("Zstd-3 DeltaQuant (q=80, 5b)", 80, delta=True)
    bench_lossy_zstd("Zstd-3 DeltaQuant+Dict (q=80)", 80, delta=True, use_dict=True)
    bench_lossy_zstd("Zstd-3 DeltaQuant (q=20, 5b)", 20, delta=True)
    bench_lossy_zstd("Zstd-3 DeltaQuant+Dict (q=20)", 20, delta=True, use_dict=True)
    bench_lossy_zstd("Zstd-3 DeltaQuant (q=10, 5b)", 10, delta=True)

    print("-" * 126)

    # 8. Our v2 GR-Delta1 (4ctx)
    ratios = fit_gear_ratios(tr)
    for label, ks, rq in [
        ("v2 GR-Delta1 (K=14, q=80, 5b)", 14, 80),
        ("v2 GR-Delta1 (K=14, q=20, 5b)", 14, 20),
        ("v2 GR-Delta1 (K=18, q=20, 5b)", 18, 20),
        ("v2 GR-Delta1 (K=14, q=10, 5b)", 14, 10),
    ]:
        cfg = SimV2Config(k_speed=ks, k_rpm=52, throttle_bits=5, brake_bits=5, seq_len=L, rpm_mode=RPM_MODE_GR_D1, rpm_q_step=rq)
        tabs = fit_sim_v2_tables(tr, cfg, gear_ratios=ratios)
        sz, et, dt = [], [], []
        ps = {c: [] for c in CHANNELS}
        rpm_mx = []
        for w in te:
            t0 = time.perf_counter()
            p = encode_sim_v2(w, tabs, cfg, gear_ratios=ratios)
            et.append((time.perf_counter() - t0) * 1000.0)
            t1 = time.perf_counter()
            r = decode_sim_v2(p, tabs, gear_ratios=ratios)
            dt.append((time.perf_counter() - t1) * 1000.0)
            assert np.array_equal(w[:, 4], r[:, 4])
            sz.append(len(p))
            for i, c in enumerate(CHANNELS):
                ps[c].append(psnr(w[:, i], r[:, i]))
            rpm_mx.append(float(np.max(np.abs(w[:, 1] - r[:, 1]))))
        def f(vals):
            fin = [v for v in vals if v != float("inf")]
            return "inf" if not fin else f"{np.mean(fin):.2f}"
        report(label, sz, et, dt, f(ps["RPM"]), f"{np.max(rpm_mx):.1f}", f(ps["Speed"]), f(ps["Throttle"]), f(ps["Brake"]), "inf", orig_b)

    print("=" * 126)

    # Whole-session batch reference (no 1.28s packet boundary -> infinite latency!)
    full_te = np.concatenate(te, axis=0)
    raw_bytes = full_te.nbytes
    z_batch = len(zc3.compress(byte_shuffle_f32(full_te.T)))
    z_batch_q80 = len(zc3.compress(b"".join(quantize_simple(w, 80, delta=True) for w in te)))
    z_batch_q20 = len(zc3.compress(b"".join(quantize_simple(w, 20, delta=True) for w in te)))
    z_batch_q10 = len(zc3.compress(b"".join(quantize_simple(w, 10, delta=True) for w in te)))
    g_batch = 20 + sum(len(gorilla_encode_col_f32(full_te[:, c])) for c in range(5))
    print(f"\nBonus — Whole-session batch (all {len(full_te):,} samples, NO 1.28s window reset, {raw_bytes:,} B FP32):")
    print(f"  Gorilla XOR (lossless FP32)         : {g_batch:>8,} B ({raw_bytes/g_batch:.2f}x)")
    print(f"  Zstd-3 + ByteShuffle (lossless FP32): {z_batch:>8,} B ({raw_bytes/z_batch:.2f}x)")
    print(f"  Zstd-3 DeltaQuant q=80 (lossy)      : {z_batch_q80:>8,} B ({raw_bytes/z_batch_q80:.2f}x)")
    print(f"  Zstd-3 DeltaQuant q=20 (lossy)      : {z_batch_q20:>8,} B ({raw_bytes/z_batch_q20:.2f}x)")
    print(f"  Zstd-3 DeltaQuant q=10 (lossy)      : {z_batch_q10:>8,} B ({raw_bytes/z_batch_q10:.2f}x)")


if __name__ == "__main__":
    main()
