"""
v2 High-Rate Sim Telemetry Codec (100 Hz Assetto Corsa / Trail-Braking Ready).

Matches every channel to its true physical signal class on synced 100 Hz data:
  - Speed       : JPEG-DCT banded quantization + lossless rANS entropy coding
  - RPM         : GR-Delta1 (4-ctx rANS using decoded Speed + lossless nGear,
                  zero Gibbs ringing, hard MaxErr <= q/2), plain D1, or JPEG-DCT
  - Throttle    : Exact 3-State mask (0% / partial / 100%) + direct n-bit partial
  - Brake       : Exact 3-State mask (0% / trail-brake / 100%) + direct n-bit partial
  - nGear       : Exact change-point event coding (lossless)

Zero training, zero codebook, ~0.1 ms per 1.28s window (128 samples @ 100 Hz).
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.config import CHANNELS
from src.rans_jpeg_codec import (
    RANS_BYTE_L,
    RANSTable,
    SCALE_BITS,
    SCALE_TOTAL,
    _pack_throttle_3state,
    _quantize_channel_banded,
    _reconstruct_channel_banded,
    _unpack_throttle_3state,
    fit_rans_tables,
    rans_decode,
    rans_encode,
)
from src.jpeg_dct_codec import _slice_bands
from src.spectral_codec import _pack_int_events, _unpack_int_events


RPM_MODE_DCT = "dct"
RPM_MODE_D1 = "d1"
RPM_MODE_GR_D1 = "gr_d1"
RPM_D1_MAX_SYM = 25
RPM_D1_ESC_SYM = 2 * RPM_D1_MAX_SYM + 1
RPM_D1_TABLE_KEY = -1
RPM_GR_MAX_SYM = 64
RPM_GR_ESC_SYM = 2 * RPM_GR_MAX_SYM + 1
RPM_GR_TABLE_KEYS = (-10, -11, -12, -13)
RPM_GR_ACCEL_THRESH = 35.0
FLAG_RPM_D1 = 1 << 0
FLAG_RPM_GR_D1 = 1 << 1
FLAG_RPM_MODE_MASK = FLAG_RPM_D1 | FLAG_RPM_GR_D1
RPM_MIN = 0.0
RPM_MAX = 18000.0


MODEL_MAGIC = b"TV2M"
MODEL_VERSION = 1
_MODE_TO_ID = {RPM_MODE_DCT: 0, RPM_MODE_D1: 1, RPM_MODE_GR_D1: 2}
_ID_TO_MODE = {v: k for k, v in _MODE_TO_ID.items()}


def _rans_decode_step(
    state: int,
    pos: int,
    data: bytes,
    tab: RANSTable,
    use_lut: bool = True,
) -> tuple[int, int, int]:
    """Decode one rANS symbol, returning (sym, new_state, new_pos) for causal context switching."""
    slot = state & (SCALE_TOTAL - 1)
    sym = tab.decode_slot(slot, use_lut=use_lut)
    f = int(tab.freq[sym])
    c = int(tab.cum[sym])
    state = f * (state >> SCALE_BITS) + (slot - c)
    n_bytes = len(data)
    while state < RANS_BYTE_L and pos < n_bytes:
        state = (state << 8) | data[pos]
        pos += 1
    return sym, state, pos


def serialize_sim_v2_model(
    cfg: SimV2Config,
    tables: dict[int, RANSTable],
    gear_ratios: dict[int, float] | None = None,
) -> bytes:
    """Serialize SimV2Config + gear_ratios + zlib-9 uint16 rANS freq tables (~500-600 B)."""
    mode_id = _MODE_TO_ID[cfg.rpm_mode]
    ratios = gear_ratios or {}
    body = bytearray()
    body.extend(
        struct.pack(
            "<HBBBBBB",
            cfg.seq_len,
            cfg.k_speed,
            cfg.k_rpm,
            cfg.throttle_bits,
            cfg.brake_bits,
            mode_id,
            cfg.rpm_q_step,
        )
    )
    body.extend(struct.pack("<B", len(ratios)))
    for g in sorted(ratios):
        body.extend(struct.pack("<Bd", int(g), float(ratios[g])))
    body.extend(struct.pack("<B", len(tables)))
    for key in sorted(tables):
        freq = np.asarray(tables[key].freq, dtype=np.uint16)
        body.extend(struct.pack("<bH", int(key), len(freq)))
        body.extend(freq.tobytes())
    compressed = zlib.compress(bytes(body), level=9)
    return MODEL_MAGIC + struct.pack("<B", MODEL_VERSION) + compressed


def deserialize_sim_v2_model(data: bytes) -> tuple[SimV2Config, dict[int, RANSTable], dict[int, float]]:
    """Deserialize bytes produced by serialize_sim_v2_model."""
    if len(data) < 5 or data[:4] != MODEL_MAGIC:
        raise ValueError("Invalid SimV2 model magic header.")
    ver = data[4]
    if ver != MODEL_VERSION:
        raise ValueError(f"Unsupported SimV2 model version: {ver}")
    body = zlib.decompress(data[5:])
    off = 0
    seq_len, k_speed, k_rpm, t_bits, b_bits, mode_id, q_step = struct.unpack_from("<HBBBBBB", body, off)
    off += 8
    cfg = SimV2Config(
        k_speed=k_speed,
        k_rpm=k_rpm,
        throttle_bits=t_bits,
        brake_bits=b_bits,
        seq_len=seq_len,
        rpm_mode=_ID_TO_MODE[mode_id],
        rpm_q_step=q_step,
    )
    (n_ratios,) = struct.unpack_from("<B", body, off)
    off += 1
    ratios: dict[int, float] = {}
    for _ in range(n_ratios):
        g, r = struct.unpack_from("<Bd", body, off)
        off += 9
        ratios[int(g)] = float(r)
    (n_tabs,) = struct.unpack_from("<B", body, off)
    off += 1
    tables: dict[int, RANSTable] = {}
    for _ in range(n_tabs):
        key, n_syms = struct.unpack_from("<bH", body, off)
        off += 3
        freq = np.frombuffer(body, dtype=np.uint16, count=n_syms, offset=off).copy()
        off += 2 * n_syms
        tables[int(key)] = RANSTable.from_freq(freq)
    return cfg, tables, ratios


def save_sim_v2_model(
    path: str | Path,
    cfg: SimV2Config,
    tables: dict[int, RANSTable],
    gear_ratios: dict[int, float] | None = None,
) -> int:
    """Write compact compressed SimV2 model to disk and return byte size."""
    blob = serialize_sim_v2_model(cfg, tables, gear_ratios)
    Path(path).write_bytes(blob)
    return len(blob)


def load_sim_v2_model(path: str | Path) -> tuple[SimV2Config, dict[int, RANSTable], dict[int, float]]:
    """Load compact compressed SimV2 model from disk."""
    return deserialize_sim_v2_model(Path(path).read_bytes())


def fit_gear_ratios(train_windows: list[np.ndarray]) -> dict[int, float]:
    """Fit median RPM/Speed gear ratios for gears >= 1 on training windows."""
    s_i, r_i, g_i = CHANNELS.index("Speed"), CHANNELS.index("RPM"), CHANNELS.index("nGear")
    cat = np.concatenate(train_windows, axis=0)
    spd, rpm, gear = cat[:, s_i], cat[:, r_i], np.rint(cat[:, g_i]).astype(np.int32)
    ratios: dict[int, float] = {}
    for g in sorted(int(v) for v in np.unique(gear) if v >= 1):
        mask = (gear == g) & (spd > 10.0)
        if np.sum(mask) >= 20:
            ratios[g] = float(np.median(rpm[mask] / spd[mask]))
    return ratios


def _gr_predict_and_ctx(
    g: int,
    g_prev: int,
    d_spd: float,
    prev: float,
    prev2: float,
    gear_ratios: dict[int, float],
) -> tuple[float, int]:
    """Causal GR-Delta1 predictor & 4-way context (0=steady-lo, 1=steady-hi, 2=neutral, 3=shift)."""
    if g in gear_ratios:
        if g == g_prev:
            ctx = 0 if abs(prev - prev2) < RPM_GR_ACCEL_THRESH else 1
            return prev + gear_ratios[g] * d_spd, ctx
        return prev, 3
    return prev, 2


def _encode_rpm_gr_d1(
    rpm: np.ndarray,
    speed_dec: np.ndarray,
    gear: np.ndarray,
    gear_ratios: dict[int, float],
    q_step: int,
) -> tuple[int, list[int], list[int], list[int]]:
    """Closed-loop GR-Delta1 encoding using decoded Speed + lossless nGear (hard MaxErr <= q/2)."""
    r0 = int(np.clip(round(float(rpm[0])), 0, 65535))
    prev = max(RPM_MIN, min(RPM_MAX, float(r0)))
    prev2 = prev
    g_int = np.rint(gear).astype(np.int32)
    # Quantize speed steps to 0.01 km/h so Python FFT and C cos() stay bit-identical across .5 boundaries
    spd_c = [round(float(v) * 100.0) for v in speed_dec]
    syms: list[int] = []
    ctxs: list[int] = []
    esc: list[int] = []
    for i in range(1, len(rpm)):
        pred, ctx = _gr_predict_and_ctx(
            int(g_int[i]),
            int(g_int[i - 1]),
            (spd_c[i] - spd_c[i - 1]) * 0.01,
            prev,
            prev2,
            gear_ratios,
        )
        pred_i = round(pred)
        val = float(rpm[i])
        k = int(round((val - pred_i) / q_step))
        if -RPM_GR_MAX_SYM <= k <= RPM_GR_MAX_SYM:
            syms.append(k + RPM_GR_MAX_SYM)
            cur = max(RPM_MIN, min(RPM_MAX, float(pred_i + k * q_step)))
        else:
            syms.append(RPM_GR_ESC_SYM)
            ev = int(np.clip(round(val), 0, 65535))
            esc.append(ev)
            cur = max(RPM_MIN, min(RPM_MAX, float(ev)))
        prev2, prev = prev, cur
        ctxs.append(ctx)
    return r0, syms, ctxs, esc


def _reconstruct_speed_exact(
    dc_s: float,
    sc_s: list[float],
    syms_s: list[int],
    seq_len: int,
    k_speed: int,
    bands_speed: tuple[tuple[int, int], ...],
) -> np.ndarray:
    """Reconstruct Speed using float16-rounded DC/scales so encoder & decoder match bit-for-bit."""
    dc16 = float(np.float16(dc_s))
    sc16 = [float(np.float16(v)) for v in sc_s]
    return np.clip(_reconstruct_channel_banded(dc16, sc16, syms_s, seq_len, k_speed, bands_speed), 0.0, 400.0)


def _default_bands(k: int) -> tuple[tuple[int, int], ...]:
    """Adaptive JPEG-style bands for any K: low=8b, mid=5b, high=3b."""
    if k <= 7:
        return ((k, 8),)
    if k <= 17:
        return ((6, 8), (k, 5))
    return ((8, 8), (24, 5), (k, 3))


def _encode_rpm_d1(rpm: np.ndarray, q_step: int) -> tuple[int, list[int], list[int]]:
    """Closed-loop first-order delta quantization for RPM (hard MaxErr <= q_step / 2)."""
    r0 = int(np.clip(round(float(rpm[0])), 0, 65535))
    prev = max(RPM_MIN, min(RPM_MAX, float(r0)))
    syms: list[int] = []
    esc: list[int] = []
    for i in range(1, len(rpm)):
        val = float(rpm[i])
        k = int(round((val - prev) / q_step))
        if -RPM_D1_MAX_SYM <= k <= RPM_D1_MAX_SYM:
            syms.append(k + RPM_D1_MAX_SYM)
            prev = max(RPM_MIN, min(RPM_MAX, prev + k * q_step))
        else:
            syms.append(RPM_D1_ESC_SYM)
            ev = int(np.clip(round(val), 0, 65535))
            esc.append(ev)
            prev = max(RPM_MIN, min(RPM_MAX, float(ev)))
    return r0, syms, esc


def _decode_rpm_d1(r0: int, syms: list[int], esc_vals: tuple[int, ...], q_step: int) -> np.ndarray:
    """Inverse of _encode_rpm_d1, matching closed-loop clamping identically."""
    out = np.empty(len(syms) + 1, dtype=np.float32)
    prev = max(RPM_MIN, min(RPM_MAX, float(r0)))
    out[0] = prev
    e_i = 0
    for i, s in enumerate(syms, start=1):
        if s == RPM_D1_ESC_SYM:
            prev = max(RPM_MIN, min(RPM_MAX, float(esc_vals[e_i])))
            e_i += 1
        else:
            prev = max(RPM_MIN, min(RPM_MAX, prev + (s - RPM_D1_MAX_SYM) * q_step))
        out[i] = prev
    return out


@dataclass
class SimV2Config:
    k_speed: int = 8
    k_rpm: int = 20
    throttle_bits: int = 5
    brake_bits: int = 5
    seq_len: int = 128
    rpm_mode: str = RPM_MODE_DCT
    rpm_q_step: int = 80

    @property
    def bands_speed(self) -> tuple[tuple[int, int], ...]:
        return _default_bands(self.k_speed)

    @property
    def bands_rpm(self) -> tuple[tuple[int, int], ...]:
        return _default_bands(self.k_rpm)


def fit_sim_v2_tables(
    train_windows: list[np.ndarray],
    cfg: SimV2Config,
    gear_ratios: dict[int, float] | None = None,
) -> dict[int, RANSTable]:
    """Fit tiny Laplace-smoothed rANS tables for Speed DCT and RPM (DCT, D1, or GR-Delta1 4ctx)."""
    histograms: dict[int, np.ndarray] = {}
    s_i, r_i, g_i = CHANNELS.index("Speed"), CHANNELS.index("RPM"), CHANNELS.index("nGear")

    def add(nbits: int, sym: int) -> None:
        if nbits not in histograms:
            q_max = (1 << (nbits - 1)) - 1
            histograms[nbits] = np.ones(2 * q_max + 1, dtype=np.int64)
        histograms[nbits][sym] += 1

    use_d1 = cfg.rpm_mode == RPM_MODE_D1
    use_gr = cfg.rpm_mode == RPM_MODE_GR_D1
    if use_d1:
        histograms[RPM_D1_TABLE_KEY] = np.ones(RPM_D1_ESC_SYM + 1, dtype=np.int64)
    elif use_gr:
        if gear_ratios is None:
            gear_ratios = fit_gear_ratios(train_windows)
        for tk in RPM_GR_TABLE_KEYS:
            histograms[tk] = np.ones(RPM_GR_ESC_SYM + 1, dtype=np.int64)

    for w in train_windows:
        dc_s, sc_s, syms_s = _quantize_channel_banded(w[:, s_i], cfg.k_speed, cfg.bands_speed)
        for sym, nbits in syms_s:
            add(nbits, sym)
        if use_d1:
            _, syms_r, _ = _encode_rpm_d1(w[:, r_i], cfg.rpm_q_step)
            h_d1 = histograms[RPM_D1_TABLE_KEY]
            for sym in syms_r:
                h_d1[sym] += 1
        elif use_gr:
            speed_dec = _reconstruct_speed_exact(
                dc_s, sc_s, [s for s, _ in syms_s], cfg.seq_len, cfg.k_speed, cfg.bands_speed
            )
            _, syms_r_gr, ctxs_gr, _ = _encode_rpm_gr_d1(
                w[:, r_i], speed_dec, w[:, g_i], gear_ratios, cfg.rpm_q_step
            )
            for sym, ctx in zip(syms_r_gr, ctxs_gr):
                histograms[RPM_GR_TABLE_KEYS[ctx]][sym] += 1
        else:
            _, _, syms_r = _quantize_channel_banded(w[:, r_i], cfg.k_rpm, cfg.bands_rpm)
            for sym, nbits in syms_r:
                add(nbits, sym)

    return {k: RANSTable(counts) for k, counts in histograms.items()}


def encode_sim_v2(
    window: np.ndarray,
    tables: dict[int, RANSTable],
    cfg: SimV2Config,
    gear_ratios: dict[int, float] | None = None,
) -> bytes:
    """Encode a (seq_len, 5) sim telemetry window (Throttle 0..100, Brake 0..1)."""
    if not (1 <= cfg.throttle_bits <= 15 and 1 <= cfg.brake_bits <= 15):
        raise ValueError("throttle_bits and brake_bits must be in [1, 15].")

    s_i, r_i, t_i, b_i, g_i = (
        CHANNELS.index("Speed"),
        CHANNELS.index("RPM"),
        CHANNELS.index("Throttle"),
        CHANNELS.index("Brake"),
        CHANNELS.index("nGear"),
    )

    use_d1 = cfg.rpm_mode == RPM_MODE_D1
    use_gr = cfg.rpm_mode == RPM_MODE_GR_D1
    dc_s, sc_s, syms_s = _quantize_channel_banded(window[:, s_i], cfg.k_speed, cfg.bands_speed)
    pairs = [(sym, tables[nb]) for (sym, nb) in syms_s]

    p_gear = _pack_int_events(window[:, g_i])
    p_thr = _pack_throttle_3state(window[:, t_i], cfg.throttle_bits)
    # Reuse 3-state encoder for continuous trail-braking pressure (scaled 0..1 -> 0..100)
    p_brk = _pack_throttle_3state(window[:, b_i] * 100.0, cfg.brake_bits)

    if use_gr:
        if gear_ratios is None:
            raise ValueError("gear_ratios is required when rpm_mode == 'gr_d1'.")
        if not (1 <= cfg.rpm_q_step <= 255):
            raise ValueError("rpm_q_step must be in [1, 255].")
        speed_dec = _reconstruct_speed_exact(
            dc_s, sc_s, [s for s, _ in syms_s], cfg.seq_len, cfg.k_speed, cfg.bands_speed
        )
        r0_u16, syms_r_gr, ctxs_gr, esc_r = _encode_rpm_gr_d1(
            window[:, r_i], speed_dec, window[:, g_i], gear_ratios, cfg.rpm_q_step
        )
        pairs.extend((sym, tables[RPM_GR_TABLE_KEYS[ctx]]) for sym, ctx in zip(syms_r_gr, ctxs_gr))
        rans_bytes = rans_encode(pairs)
        esc_bytes = struct.pack(f"<{len(esc_r)}H", *esc_r) if esc_r else b""
        pedal_bits = (cfg.throttle_bits << 4) | cfg.brake_bits
        header = struct.pack("<HBBBB", cfg.seq_len, cfg.k_speed, cfg.rpm_q_step, pedal_bits, FLAG_RPM_GR_D1)
        meta = struct.pack(f"<eB{len(sc_s)}eH", dc_s, len(sc_s), *sc_s, r0_u16)
        rans_block = struct.pack("<H", len(rans_bytes)) + rans_bytes + esc_bytes
        # Place lossless p_gear BEFORE rans_block so decoder has exact gear for causal context
        return header + meta + p_gear + rans_block + p_thr + p_brk

    if use_d1:
        if not (1 <= cfg.rpm_q_step <= 255):
            raise ValueError("rpm_q_step must be in [1, 255].")
        r0_u16, syms_r_d1, esc_r = _encode_rpm_d1(window[:, r_i], cfg.rpm_q_step)
        tab_d1 = tables[RPM_D1_TABLE_KEY]
        pairs.extend((sym, tab_d1) for sym in syms_r_d1)
        rpm_param = cfg.rpm_q_step
        flags = FLAG_RPM_D1
        rpm_meta = struct.pack("<H", r0_u16)
        esc_bytes = struct.pack(f"<{len(esc_r)}H", *esc_r) if esc_r else b""
    else:
        dc_r, sc_r, syms_r = _quantize_channel_banded(window[:, r_i], cfg.k_rpm, cfg.bands_rpm)
        pairs.extend((sym, tables[nb]) for (sym, nb) in syms_r)
        rpm_param = cfg.k_rpm
        flags = 0
        rpm_meta = struct.pack(f"<eB{len(sc_r)}e", dc_r, len(sc_r), *sc_r)
        esc_bytes = b""

    rans_bytes = rans_encode(pairs)

    pedal_bits = (cfg.throttle_bits << 4) | cfg.brake_bits
    header = struct.pack("<HBBBB", cfg.seq_len, cfg.k_speed, rpm_param, pedal_bits, flags)
    meta = struct.pack(f"<eB{len(sc_s)}e", dc_s, len(sc_s), *sc_s) + rpm_meta
    rans_block = struct.pack("<H", len(rans_bytes)) + rans_bytes + esc_bytes
    return header + meta + rans_block + p_thr + p_brk + p_gear


def decode_sim_v2(
    payload: bytes,
    tables: dict[int, RANSTable],
    gear_ratios: dict[int, float] | None = None,
    use_lut: bool = True,
) -> np.ndarray:
    """Decode a payload produced by encode_sim_v2 back into (seq_len, 5) float32."""
    seq_len, k_s, rpm_param, pedal_bits, flags = struct.unpack_from("<HBBBB", payload, 0)
    t_bits = (pedal_bits >> 4) & 0x0F
    b_bits = pedal_bits & 0x0F
    mode_flag = flags & FLAG_RPM_MODE_MASK
    use_gr = mode_flag == FLAG_RPM_GR_D1
    use_d1 = mode_flag == FLAG_RPM_D1
    offset = 6

    dc_s, n_sc_s = struct.unpack_from("<eB", payload, offset)
    offset += 3
    sc_s = list(struct.unpack_from(f"<{n_sc_s}e", payload, offset))
    offset += 2 * n_sc_s
    bands_s = _default_bands(k_s)

    if use_gr:
        if gear_ratios is None:
            raise ValueError("gear_ratios is required to decode a GR-Delta1 payload.")
        (r0_u16,) = struct.unpack_from("<H", payload, offset)
        offset += 2
        gear, offset = _unpack_int_events(payload, offset, seq_len)
        g_int = np.rint(gear).astype(np.int32)

        (rans_len,) = struct.unpack_from("<H", payload, offset)
        offset += 2
        rans_bytes = payload[offset : offset + rans_len]
        esc_offset = offset + rans_len

        (state,) = struct.unpack_from("<I", rans_bytes, 0)
        pos = 4
        syms_s: list[int] = []
        for start, end_excl, nb in _slice_bands(k_s, bands_s):
            tab = tables[nb]
            for _ in range(end_excl - start):
                sym, state, pos = _rans_decode_step(state, pos, rans_bytes, tab, use_lut=use_lut)
                syms_s.append(sym)
        speed = _reconstruct_speed_exact(float(dc_s), [float(v) for v in sc_s], syms_s, seq_len, k_s, bands_s)

        rpm = np.empty(seq_len, dtype=np.float32)
        prev = max(RPM_MIN, min(RPM_MAX, float(r0_u16)))
        prev2 = prev
        rpm[0] = prev
        spd_c = [round(float(v) * 100.0) for v in speed]
        e_i = 0
        for i in range(1, seq_len):
            pred, ctx = _gr_predict_and_ctx(
                int(g_int[i]),
                int(g_int[i - 1]),
                (spd_c[i] - spd_c[i - 1]) * 0.01,
                prev,
                prev2,
                gear_ratios,
            )
            sym, state, pos = _rans_decode_step(state, pos, rans_bytes, tables[RPM_GR_TABLE_KEYS[ctx]], use_lut=use_lut)
            if sym == RPM_GR_ESC_SYM:
                (ev,) = struct.unpack_from("<H", payload, esc_offset + 2 * e_i)
                e_i += 1
                cur = max(RPM_MIN, min(RPM_MAX, float(ev)))
            else:
                pred_i = round(pred)
                cur = max(RPM_MIN, min(RPM_MAX, float(pred_i + (sym - RPM_GR_MAX_SYM) * rpm_param)))
            rpm[i] = cur
            prev2, prev = prev, cur

        offset = esc_offset + 2 * e_i
        throttle, offset = _unpack_throttle_3state(payload, offset, seq_len, t_bits)
        brake_100, offset = _unpack_throttle_3state(payload, offset, seq_len, b_bits)
        brake = brake_100 / 100.0
    else:
        if use_d1:
            (r0_u16,) = struct.unpack_from("<H", payload, offset)
            offset += 2
        else:
            dc_r, n_sc_r = struct.unpack_from("<eB", payload, offset)
            offset += 3
            sc_r = list(struct.unpack_from(f"<{n_sc_r}e", payload, offset))
            offset += 2 * n_sc_r

        (rans_len,) = struct.unpack_from("<H", payload, offset)
        offset += 2
        rans_bytes = payload[offset : offset + rans_len]
        offset += rans_len

        tab_seq: list[RANSTable] = []
        n_speed = 0
        for start, end_excl, nb in _slice_bands(k_s, bands_s):
            n = end_excl - start
            tab_seq.extend([tables[nb]] * n)
            n_speed += n

        if use_d1:
            tab_seq.extend([tables[RPM_D1_TABLE_KEY]] * (seq_len - 1))
        else:
            bands_r = _default_bands(rpm_param)
            for start, end_excl, nb in _slice_bands(rpm_param, bands_r):
                tab_seq.extend([tables[nb]] * (end_excl - start))

        decoded = rans_decode(rans_bytes, tab_seq, use_lut=use_lut)
        speed = _reconstruct_speed_exact(float(dc_s), [float(v) for v in sc_s], decoded[:n_speed], seq_len, k_s, bands_s)

        if use_d1:
            rpm_syms = decoded[n_speed:]
            n_esc = sum(1 for s in rpm_syms if s == RPM_D1_ESC_SYM)
            esc_vals = struct.unpack_from(f"<{n_esc}H", payload, offset) if n_esc else ()
            offset += 2 * n_esc
            rpm = _decode_rpm_d1(r0_u16, rpm_syms, esc_vals, rpm_param)
        else:
            rpm = np.clip(_reconstruct_channel_banded(float(dc_r), [float(v) for v in sc_r], decoded[n_speed:], seq_len, rpm_param, bands_r), RPM_MIN, RPM_MAX)

        throttle, offset = _unpack_throttle_3state(payload, offset, seq_len, t_bits)
        brake_100, offset = _unpack_throttle_3state(payload, offset, seq_len, b_bits)
        brake = brake_100 / 100.0
        gear, offset = _unpack_int_events(payload, offset, seq_len)

    out = np.empty((seq_len, len(CHANNELS)), dtype=np.float32)
    out[:, CHANNELS.index("Speed")] = speed
    out[:, CHANNELS.index("RPM")] = rpm
    out[:, CHANNELS.index("Throttle")] = throttle
    out[:, CHANNELS.index("Brake")] = brake
    out[:, CHANNELS.index("nGear")] = gear
    return out
