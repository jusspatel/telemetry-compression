"""
3. RVQ (Residual Vector Quantization) Codec — EnCodec / SoundStream Style.

Replaces continuous curves with a tiny sequence of dictionary (codebook) IDs:
  - Slices each 128-step continuous window (Speed, RPM, Throttle) into short
    maneuver chunks (e.g. sub_len=16 -> 8 chunks per window, 3.2s each).
  - Stage 1 picks the closest archetypal chunk shape (1 byte ID).
  - Stage 2 picks the closest residual-error shape (1 byte ID), and so on.
  - Because codebooks are hierarchical, you get VARIABLE BITRATE for free:
    transmit 1, 2, 4, 6, or 8 stages without retraining!
  - Discrete Brake & nGear remain exact lossless change-point events.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

from src.config import CHANNELS, WINDOW_SIZE
from src.spectral_codec import (
    _pack_binary_events,
    _pack_int_events,
    _unpack_binary_events,
    _unpack_int_events,
)

CONT_IDX = [CHANNELS.index("Speed"), CHANNELS.index("RPM"), CHANNELS.index("Throttle")]


def _kmeans(data: np.ndarray, k: int, iters: int = 20, seed: int = 42) -> np.ndarray:
    """Simple, deterministic NumPy K-Means returning centroids of shape (k, dim)."""
    rng = np.random.default_rng(seed)
    n, d = data.shape
    if n < k:
        # Pad with small noise duplicates if dataset is tiny
        idx = rng.integers(0, n, size=k)
        centroids = data[idx].copy() + rng.normal(0.0, 1e-3, size=(k, d)).astype(np.float32)
    else:
        idx = rng.choice(n, size=k, replace=False)
        centroids = data[idx].copy()

    for _ in range(iters):
        # Squared Euclidean distance: ||x||^2 + ||c||^2 - 2 x.c
        x_sq = np.sum(data * data, axis=1, keepdims=True)
        c_sq = np.sum(centroids * centroids, axis=1, keepdims=True).T
        dists = x_sq + c_sq - 2.0 * (data @ centroids.T)
        labels = np.argmin(dists, axis=1)

        new_centroids = centroids.copy()
        for j in range(k):
            mask = labels == j
            if np.any(mask):
                new_centroids[j] = np.mean(data[mask], axis=0)
            else:
                new_centroids[j] = data[rng.integers(0, n)]
        if np.allclose(new_centroids, centroids, atol=1e-4):
            break
        centroids = new_centroids
    return centroids.astype(np.float32)


@dataclass
class RVQCodec:
    sub_len: int
    codebook_size: int
    codebooks: list[np.ndarray]  # each (codebook_size, sub_len * 3)
    mean: np.ndarray             # (3,)
    std: np.ndarray              # (3,)

    @property
    def max_stages(self) -> int:
        return len(self.codebooks)

    @classmethod
    def fit(
        cls,
        windows: list[np.ndarray],
        sub_len: int = 16,
        num_stages: int = 8,
        codebook_size: int = 256,
        iters: int = 20,
        max_chunks: int = 20000,
        seed: int = 42,
    ) -> "RVQCodec":
        """Train hierarchical residual codebooks on training telemetry windows."""
        if not windows:
            raise ValueError("Cannot fit RVQCodec on empty windows list.")
        if codebook_size > 256:
            raise ValueError("codebook_size must be <= 256 to pack each ID into 1 byte.")
        if WINDOW_SIZE % sub_len != 0:
            raise ValueError(f"WINDOW_SIZE ({WINDOW_SIZE}) must be divisible by sub_len ({sub_len}).")

        arr = np.stack([w[:, CONT_IDX].astype(np.float32) for w in windows], axis=0)  # (N, L, 3)
        mean = arr.mean(axis=(0, 1))
        std = arr.std(axis=(0, 1)) + 1e-6
        norm = (arr - mean) / std

        n, seq_len, c = norm.shape
        chunks = norm.reshape(n * (seq_len // sub_len), sub_len * c)
        if chunks.shape[0] > max_chunks:
            rng = np.random.default_rng(seed)
            sel = rng.choice(chunks.shape[0], size=max_chunks, replace=False)
            chunks = chunks[sel]

        residual = chunks.copy()
        codebooks: list[np.ndarray] = []
        for s in range(num_stages):
            cb = _kmeans(residual, k=codebook_size, iters=iters, seed=seed + s)
            x_sq = np.sum(residual * residual, axis=1, keepdims=True)
            c_sq = np.sum(cb * cb, axis=1, keepdims=True).T
            ids = np.argmin(x_sq + c_sq - 2.0 * (residual @ cb.T), axis=1)
            residual = residual - cb[ids]
            codebooks.append(cb)

        return cls(
            sub_len=sub_len,
            codebook_size=codebook_size,
            codebooks=codebooks,
            mean=mean.astype(np.float32),
            std=std.astype(np.float32),
        )

    def encode_window(self, window: np.ndarray, num_stages: int | None = None) -> bytes:
        """Encode a (seq_len, 5) window into compact RVQ codebook IDs + exact discrete events."""
        stages = self.max_stages if num_stages is None else int(num_stages)
        if not (1 <= stages <= self.max_stages):
            raise ValueError(f"num_stages ({stages}) must be in [1, {self.max_stages}]")

        seq_len = window.shape[0]
        if seq_len % self.sub_len != 0:
            raise ValueError(f"seq_len ({seq_len}) must be divisible by sub_len ({self.sub_len}).")

        cont = (window[:, CONT_IDX].astype(np.float32) - self.mean) / self.std
        n_chunks = seq_len // self.sub_len
        residual = cont.reshape(n_chunks, self.sub_len * 3)

        # Store stage-major: [stage0 ids (n_chunks B), stage1 ids (n_chunks B), ...]
        all_ids = np.empty((stages, n_chunks), dtype=np.uint8)
        for s in range(stages):
            cb = self.codebooks[s]
            x_sq = np.sum(residual * residual, axis=1, keepdims=True)
            c_sq = np.sum(cb * cb, axis=1, keepdims=True).T
            ids = np.argmin(x_sq + c_sq - 2.0 * (residual @ cb.T), axis=1)
            all_ids[s] = ids.astype(np.uint8)
            residual = residual - cb[ids]

        # Header (4 bytes): seq_len (u16), sub_len (u8), stages (u8)
        header = struct.pack("<HBB", seq_len, self.sub_len, stages)
        p_brake = _pack_binary_events(window[:, CHANNELS.index("Brake")])
        p_gear = _pack_int_events(window[:, CHANNELS.index("nGear")])
        return header + all_ids.tobytes() + p_brake + p_gear

    def decode_window(self, payload: bytes) -> np.ndarray:
        """Decode an RVQ byte payload back into (seq_len, 5) float32."""
        seq_len, sub_len, stages = struct.unpack_from("<HBB", payload, 0)
        offset = 4
        n_chunks = seq_len // sub_len
        id_bytes = stages * n_chunks
        all_ids = np.frombuffer(payload, dtype=np.uint8, count=id_bytes, offset=offset).reshape(stages, n_chunks)
        offset += id_bytes

        recon = np.zeros((n_chunks, sub_len * 3), dtype=np.float32)
        for s in range(stages):
            recon += self.codebooks[s][all_ids[s]]

        cont = recon.reshape(seq_len, 3) * self.std + self.mean
        brake, offset = _unpack_binary_events(payload, offset, seq_len)
        gear, offset = _unpack_int_events(payload, offset, seq_len)

        out = np.empty((seq_len, len(CHANNELS)), dtype=np.float32)
        out[:, CHANNELS.index("Speed")] = np.clip(cont[:, 0], 0.0, 400.0)
        out[:, CHANNELS.index("RPM")] = np.clip(cont[:, 1], 0.0, 18000.0)
        out[:, CHANNELS.index("Throttle")] = np.clip(cont[:, 2], 0.0, 100.0)
        out[:, CHANNELS.index("Brake")] = brake
        out[:, CHANNELS.index("nGear")] = gear
        return out
