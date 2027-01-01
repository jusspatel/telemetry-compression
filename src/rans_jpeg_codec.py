"""
Lossless rANS (Range Asymmetric Numeral Systems) Entropy Coder on top of JPEG-DCT.

Replaces fixed-width bit-packing of the quantized AC DCT coefficients with a
single byte-renormalized rANS bitstream (Fabian Giesen's standard uint32 layout).

Because it is 100% lossless over JPEG-DCT's quantized integers:
  - PSNR is BIT-FOR-BIT IDENTICAL to JPEG-DCT.
  - Small coefficients (0, +-1, +-2) cost ~1-2 bits instead of a fixed 3-8 bits.
  - Frequency tables are Laplace-smoothed (min count = 1) so unseen tracks like
    Monaco can never hit a zero-probability symbol.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np

from src.config import CHANNELS, WINDOW_SIZE
from src.jpeg_dct_codec import (
    DEFAULT_BANDS_RPM,
    DEFAULT_BANDS_SPEED,
    DEFAULT_BANDS_THROTTLE,
    _BitReader,
    _BitWriter,
    _slice_bands,
)
from src.spectral_codec import (
    _pack_binary_events,
    _pack_int_events,
    _pack_sparse_residual,
    _unpack_binary_events,
    _unpack_int_events,
    _unpack_sparse_residual,
    dct,
    idct,
)

SCALE_BITS = 12
SCALE_TOTAL = 1 << SCALE_BITS  # 4096
RANS_BYTE_L = 1 << 23          # Standard byte-renormalized uint32 lower bound


class RANSTable:
    """Normalized integer frequency table summing strictly to SCALE_TOTAL (4096)."""

    def __init__(self, counts: np.ndarray) -> None:
        counts = np.maximum(counts.astype(np.int64), 1)  # Laplace smoothing
        n_syms = len(counts)
        if n_syms > SCALE_TOTAL:
            raise ValueError(f"Alphabet size {n_syms} exceeds SCALE_TOTAL {SCALE_TOTAL}")

        # Scale proportionally to SCALE_TOTAL while keeping every symbol >= 1
        scaled = np.maximum(np.rint(counts * (SCALE_TOTAL / counts.sum())).astype(np.int64), 1)
        diff = int(SCALE_TOTAL - scaled.sum())
        # Adjust the most frequent symbol(s) so sum == SCALE_TOTAL exactly
        order = np.argsort(-scaled)
        i = 0
        while diff != 0:
            idx = int(order[i % n_syms])
            if diff > 0:
                scaled[idx] += 1
                diff -= 1
            elif scaled[idx] > 1:
                scaled[idx] -= 1
                diff += 1
            i += 1

        self.freq = scaled.astype(np.uint16)
        self.cum = np.zeros(n_syms, dtype=np.uint16)
        self.cum[1:] = np.cumsum(self.freq[:-1], dtype=np.uint32).astype(np.uint16)
        self._slot_to_sym: np.ndarray | None = None

    @classmethod
    def from_freq(cls, freq: np.ndarray) -> "RANSTable":
        """Build directly from normalized uint16 frequencies summing strictly to SCALE_TOTAL."""
        arr = np.asarray(freq, dtype=np.uint16)
        if int(arr.sum(dtype=np.uint64)) != SCALE_TOTAL:
            raise ValueError(f"Normalized frequencies must sum to {SCALE_TOTAL}, got {int(arr.sum())}")
        if np.any(arr == 0):
            raise ValueError("All rANS symbol frequencies must be >= 1.")
        obj = cls.__new__(cls)
        obj.freq = arr.copy()
        obj.cum = np.zeros(len(arr), dtype=np.uint16)
        obj.cum[1:] = np.cumsum(obj.freq[:-1], dtype=np.uint32).astype(np.uint16)
        obj._slot_to_sym = None
        return obj

    @property
    def slot_to_sym(self) -> np.ndarray:
        """Lazy compact decode LUT (uint8 for <=256 symbols -> 4 KB instead of 16 KB)."""
        lut = self._slot_to_sym
        if lut is None:
            n_syms = len(self.freq)
            dtype = np.uint8 if n_syms <= 256 else np.uint16
            lut = np.empty(SCALE_TOTAL, dtype=dtype)
            for s in range(n_syms):
                start = int(self.cum[s])
                end = start + int(self.freq[s])
                lut[start:end] = s
            self._slot_to_sym = lut
        return lut

    def decode_slot(self, slot: int, use_lut: bool = True) -> int:
        """Map slot in [0..SCALE_TOTAL-1] to symbol id (O(1) LUT or zero-RAM binary search)."""
        if use_lut:
            return int(self.slot_to_sym[slot])
        return int(np.searchsorted(self.cum, slot, side="right")) - 1


def rans_encode(symbols: list[tuple[int, RANSTable]]) -> bytes:
    """
    Encode a sequence of (symbol_id, table) pairs into a compact byte stream.
    rANS is LIFO, so symbols are processed in reverse order and read forward on decode.
    """
    state = RANS_BYTE_L
    out = bytearray()

    for sym, tab in reversed(symbols):
        f = int(tab.freq[sym])
        c = int(tab.cum[sym])
        # Renormalize so updated state stays inside uint32 bounds
        x_max = ((RANS_BYTE_L >> SCALE_BITS) << 8) * f
        while state >= x_max:
            out.append(state & 0xFF)
            state >>= 8
        state = (state // f) * SCALE_TOTAL + (state % f) + c

    # Final 4-byte state header + reversed emitted bytes
    out.reverse()
    return struct.pack("<I", state) + bytes(out)


def rans_decode(data: bytes, tables: list[RANSTable], use_lut: bool = True) -> list[int]:
    """Decode len(tables) symbols from a byte stream produced by rans_encode."""
    (state,) = struct.unpack_from("<I", data, 0)
    pos = 4
    n_bytes = len(data)
    decoded: list[int] = []

    for tab in tables:
        slot = state & (SCALE_TOTAL - 1)
        sym = tab.decode_slot(slot, use_lut=use_lut)
        decoded.append(sym)
        f = int(tab.freq[sym])
        c = int(tab.cum[sym])
        state = f * (state >> SCALE_BITS) + (slot - c)
        while state < RANS_BYTE_L and pos < n_bytes:
            state = (state << 8) | data[pos]
            pos += 1

    return decoded


FLAG_PHYSICS_BOUNDS = 1 << 0
FLAG_THR_3STATE = 1 << 1


@dataclass
class RANSJpegConfig:
    k_speed: int = 16
    k_rpm: int = 52
    k_throttle: int = 32
    throttle_top_r: int = 8
    throttle_mode: str = "dct"       # "dct" or "3state"
    throttle_partial_bits: int = 5   # used when throttle_mode == "3state" (5 -> +-1.6% max error)
    bands_speed: tuple[tuple[int, int], ...] = field(default_factory=lambda: DEFAULT_BANDS_SPEED)
    bands_rpm: tuple[tuple[int, int], ...] = field(default_factory=lambda: DEFAULT_BANDS_RPM)
    bands_throttle: tuple[tuple[int, int], ...] = field(default_factory=lambda: DEFAULT_BANDS_THROTTLE)
    seq_len: int = WINDOW_SIZE
    use_physics_bounds: bool = True


def _pack_throttle_3state(thr: np.ndarray, nbits: int) -> bytes:
    """
    Exact 3-state change-point map (0=OFF, 1=PARTIAL, 2=FULL) with 2-bit packed
    state labels + direct nbits packing of ONLY the partial-throttle samples.
    Zero cosine waves -> zero Gibbs ringing anywhere on Throttle.
    """
    t = np.clip(thr.astype(np.float32), 0.0, 100.0)
    states = np.ones(len(t), dtype=np.uint8)
    states[t <= 0.5] = 0
    states[t >= 99.5] = 2

    init = int(states[0])
    chg_idx = np.nonzero(states[1:] != states[:-1])[0] + 1
    chg_val = states[chg_idx]
    n_chg = len(chg_idx)
    packed_vals = bytearray((n_chg + 3) // 4)
    for i, v in enumerate(chg_val):
        packed_vals[i // 4] |= (int(v) & 0x03) << (2 * (i % 4))

    mask_bytes = bytes([init, n_chg]) + chg_idx.astype(np.uint8).tobytes() + bytes(packed_vals)

    partial_pos = np.nonzero(states == 1)[0]
    if len(partial_pos) == 0:
        return mask_bytes

    levels = (1 << nbits) - 1
    q = np.clip(np.rint(t[partial_pos] / 100.0 * levels), 0, levels).astype(np.int32)
    bw = _BitWriter()
    for val in q:
        bw.write(int(val), nbits)
    return mask_bytes + bw.finish()


def _unpack_throttle_3state(buf: bytes, offset: int, seq_len: int, nbits: int) -> tuple[np.ndarray, int]:
    init = buf[offset]
    n_chg = buf[offset + 1]
    offset += 2
    chg_idx = np.frombuffer(buf, dtype=np.uint8, count=n_chg, offset=offset)
    offset += n_chg
    n_val_bytes = (n_chg + 3) // 4
    packed_vals = buf[offset : offset + n_val_bytes]
    offset += n_val_bytes

    states = np.empty(seq_len, dtype=np.uint8)
    cur = init
    prev = 0
    for i, idx in enumerate(chg_idx):
        idx_i = int(idx)
        states[prev:idx_i] = cur
        cur = (packed_vals[i // 4] >> (2 * (i % 4))) & 0x03
        prev = idx_i
    states[prev:] = cur

    out = np.empty(seq_len, dtype=np.float32)
    out[states == 0] = 0.0
    out[states == 2] = 100.0

    partial_pos = np.nonzero(states == 1)[0]
    n_p = len(partial_pos)
    if n_p > 0:
        n_raw_bytes = (n_p * nbits + 7) // 8
        br = _BitReader(buf[offset : offset + n_raw_bytes])
        offset += n_raw_bytes
        levels = float((1 << nbits) - 1)
        vals = np.array([br.read(nbits) for _ in range(n_p)], dtype=np.float32) * (100.0 / levels)
        out[partial_pos] = np.clip(vals, 0.0, 100.0)

    return out, offset


def _quantize_channel_banded(x: np.ndarray, k: int, bands: tuple[tuple[int, int], ...]):
    """Return (dc_mean_f16, scales_list, list of (unsigned_sym, nbits, q_max))."""
    seq_len = len(x)
    coeffs = dct(x.astype(np.float32), type=2, norm="ortho")[:k]
    dc_mean = float(np.float16(coeffs[0] / np.sqrt(seq_len)))
    slices = _slice_bands(k, bands)

    scales: list[float] = []
    syms: list[tuple[int, int]] = []  # (unsigned_sym, nbits)
    for start, end_excl, nbits in slices:
        seg = coeffs[start:end_excl]
        q_max = (1 << (nbits - 1)) - 1
        max_abs = float(np.max(np.abs(seg)))
        scale = float(np.float16(max_abs / q_max)) if (max_abs > 1e-8 and q_max > 0) else 1.0
        if scale == 0.0:
            scale = 1.0
        scales.append(scale)
        q = np.clip(np.rint(seg / scale), -q_max, q_max).astype(np.int32)
        for val in q:
            syms.append((int(val) + q_max, nbits))
    return dc_mean, scales, syms


def _reconstruct_channel_banded(dc_mean: float, scales: list[float], syms: list[int], seq_len: int, k: int, bands: tuple[tuple[int, int], ...]) -> np.ndarray:
    coeffs = np.zeros(seq_len, dtype=np.float32)
    coeffs[0] = float(dc_mean) * float(np.sqrt(seq_len))
    slices = _slice_bands(k, bands)
    pos = 0
    for (start, end_excl, nbits), scale in zip(slices, scales):
        q_max = (1 << (nbits - 1)) - 1
        for idx in range(start, end_excl):
            coeffs[idx] = float(syms[pos] - q_max) * float(scale)
            pos += 1
    return idct(coeffs, type=2, norm="ortho").astype(np.float32)


def fit_rans_tables(windows: list[np.ndarray], cfg: RANSJpegConfig | None = None) -> dict[int, RANSTable]:
    """
    Build one shared rANS probability table per band bit-width (nbits) from
    training windows. Tiny (< 1 KB total) and Laplace-smoothed for unseen tracks.
    """
    cfg = cfg or RANSJpegConfig()
    histograms: dict[int, np.ndarray] = {}

    def add_bits(nbits: int, sym: int) -> None:
        if nbits not in histograms:
            q_max = (1 << (nbits - 1)) - 1
            histograms[nbits] = np.ones(2 * q_max + 1, dtype=np.int64)  # Laplace init
        histograms[nbits][sym] += 1

    ch_specs = [
        (CHANNELS.index("Speed"), cfg.k_speed, cfg.bands_speed),
        (CHANNELS.index("RPM"), cfg.k_rpm, cfg.bands_rpm),
        (CHANNELS.index("Throttle"), cfg.k_throttle, cfg.bands_throttle),
    ]
    for w in windows:
        w32 = w.astype(np.float32)
        for ch_i, k, bands in ch_specs:
            _, _, syms = _quantize_channel_banded(w32[:, ch_i], k, bands)
            for sym, nbits in syms:
                add_bits(nbits, sym)

    return {nbits: RANSTable(counts) for nbits, counts in histograms.items()}


def encode_rans_jpeg_window(window: np.ndarray, tables: dict[int, RANSTable], cfg: RANSJpegConfig | None = None) -> bytes:
    """Encode a (seq_len, 5) window using JPEG-DCT + lossless rANS (+ optional 3-state Throttle)."""
    cfg = cfg or RANSJpegConfig()
    s_i, r_i, t_i = CHANNELS.index("Speed"), CHANNELS.index("RPM"), CHANNELS.index("Throttle")
    b_i, g_i = CHANNELS.index("Brake"), CHANNELS.index("nGear")
    use_3state = cfg.throttle_mode == "3state"

    dc_s, sc_s, syms_s = _quantize_channel_banded(window[:, s_i], cfg.k_speed, cfg.bands_speed)
    dc_r, sc_r, syms_r = _quantize_channel_banded(window[:, r_i], cfg.k_rpm, cfg.bands_rpm)

    flags = (FLAG_PHYSICS_BOUNDS if cfg.use_physics_bounds else 0) | (FLAG_THR_3STATE if use_3state else 0)

    if use_3state:
        # rANS covers Speed + RPM AC symbols; Throttle uses exact 3-state + nbits partial
        all_pairs = [(sym, tables[nbits]) for (sym, nbits) in (syms_s + syms_r)]
        rans_bytes = rans_encode(all_pairs)
        header = struct.pack("<HBBBBB", cfg.seq_len, cfg.k_speed, cfg.k_rpm, cfg.throttle_partial_bits, 0, flags)
        meta = b""
        for dc, sc in ((dc_s, sc_s), (dc_r, sc_r)):
            meta += struct.pack(f"<eB{len(sc)}e", dc, len(sc), *sc)
        rans_block = struct.pack("<H", len(rans_bytes)) + rans_bytes
        thr_block = _pack_throttle_3state(window[:, t_i], cfg.throttle_partial_bits)
    else:
        dc_t, sc_t, syms_t = _quantize_channel_banded(window[:, t_i], cfg.k_throttle, cfg.bands_throttle)
        # Single shared rANS stream across all 3 channels (saves 8 bytes of state headers!)
        all_pairs = [(sym, tables[nbits]) for (sym, nbits) in (syms_s + syms_r + syms_t)]
        rans_bytes = rans_encode(all_pairs)
        header = struct.pack("<HBBBBB", cfg.seq_len, cfg.k_speed, cfg.k_rpm, cfg.k_throttle, cfg.throttle_top_r, flags)
        meta = b""
        for dc, sc in ((dc_s, sc_s), (dc_r, sc_r), (dc_t, sc_t)):
            meta += struct.pack(f"<eB{len(sc)}e", dc, len(sc), *sc)
        rans_block = struct.pack("<H", len(rans_bytes)) + rans_bytes
        if cfg.throttle_top_r > 0:
            t_ints = [s for (s, _) in syms_t]
            rec_t = _reconstruct_channel_banded(dc_t, sc_t, t_ints, cfg.seq_len, cfg.k_throttle, cfg.bands_throttle)
            if cfg.use_physics_bounds:
                rec_t = np.clip(rec_t, 0.0, 100.0)
            thr_block = _pack_sparse_residual(window[:, t_i].astype(np.float32), rec_t, cfg.throttle_top_r)
        else:
            thr_block = b""

    p_brake = _pack_binary_events(window[:, b_i])
    p_gear = _pack_int_events(window[:, g_i])
    return header + meta + rans_block + thr_block + p_brake + p_gear


def decode_rans_jpeg_window(payload: bytes, tables: dict[int, RANSTable], cfg: RANSJpegConfig | None = None) -> np.ndarray:
    """Decode a payload produced by encode_rans_jpeg_window back into (seq_len, 5) float32."""
    cfg = cfg or RANSJpegConfig()
    seq_len, k_s, k_r, k_t_or_bits, top_r, flags = struct.unpack_from("<HBBBBB", payload, 0)
    offset = 7
    use_bounds = bool(flags & FLAG_PHYSICS_BOUNDS)
    use_3state = bool(flags & FLAG_THR_3STATE)

    n_dct_ch = 2 if use_3state else 3
    dcs: list[float] = []
    scs: list[list[float]] = []
    for _ in range(n_dct_ch):
        dc, n_sc = struct.unpack_from("<eB", payload, offset)
        offset += 3
        sc = list(struct.unpack_from(f"<{n_sc}e", payload, offset))
        offset += 2 * n_sc
        dcs.append(float(dc))
        scs.append([float(v) for v in sc])

    (rans_len,) = struct.unpack_from("<H", payload, offset)
    offset += 2
    rans_bytes = payload[offset : offset + rans_len]
    offset += rans_len

    # Build exact table order matching encoder
    ch_spec = ((k_s, cfg.bands_speed), (k_r, cfg.bands_rpm)) if use_3state else (
        (k_s, cfg.bands_speed), (k_r, cfg.bands_rpm), (k_t_or_bits, cfg.bands_throttle)
    )
    tab_seq: list[RANSTable] = []
    counts: list[int] = []
    for k, bands in ch_spec:
        c = 0
        for start, end_excl, nbits in _slice_bands(k, bands):
            tab = tables[nbits]
            n = end_excl - start
            tab_seq.extend([tab] * n)
            c += n
        counts.append(c)

    decoded = rans_decode(rans_bytes, tab_seq)
    s_syms = decoded[: counts[0]]
    r_syms = decoded[counts[0] : counts[0] + counts[1]]

    speed = _reconstruct_channel_banded(dcs[0], scs[0], s_syms, seq_len, k_s, cfg.bands_speed)
    rpm = _reconstruct_channel_banded(dcs[1], scs[1], r_syms, seq_len, k_r, cfg.bands_rpm)

    if use_3state:
        throttle, offset = _unpack_throttle_3state(payload, offset, seq_len, nbits=k_t_or_bits)
    else:
        t_syms = decoded[counts[0] + counts[1] :]
        throttle = _reconstruct_channel_banded(dcs[2], scs[2], t_syms, seq_len, k_t_or_bits, cfg.bands_throttle)
        if use_bounds:
            throttle = np.clip(throttle, 0.0, 100.0)
        if top_r > 0:
            patch, offset = _unpack_sparse_residual(payload, offset, top_r, seq_len)
            throttle = throttle + patch
            if use_bounds:
                throttle = np.clip(throttle, 0.0, 100.0)
        if use_bounds:
            throttle = np.where(throttle <= 2.5, 0.0, throttle)
            throttle = np.where(throttle >= 97.5, 100.0, throttle)

    brake, offset = _unpack_binary_events(payload, offset, seq_len)
    gear, offset = _unpack_int_events(payload, offset, seq_len)

    if use_bounds:
        speed = np.clip(speed, 0.0, 400.0)
        rpm = np.clip(rpm, 0.0, 18000.0)

    out = np.empty((seq_len, len(CHANNELS)), dtype=np.float32)
    out[:, CHANNELS.index("Speed")] = speed
    out[:, CHANNELS.index("RPM")] = rpm
    out[:, CHANNELS.index("Throttle")] = throttle
    out[:, CHANNELS.index("Brake")] = brake
    out[:, CHANNELS.index("nGear")] = gear
    return out
