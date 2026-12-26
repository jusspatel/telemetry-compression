import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.ao.quantization import QuantStub, DeQuantStub
from torch.nn.quantized import FloatFunctional

from src.config import CHANNELS, WINDOW_SIZE
from src.model import TelemetryCNNDecoder


def build_hankel_filters(seq_len: int, num_filters: int, scale_quarter: bool = True) -> np.ndarray:
    """
    Construct the top-K spectral filters from the symmetric Hankel matrix
    used in Spectral State Space Models (Agarwal et al., 2024):

        H[i, j] = 2 / ((i + j)^3 - (i + j)),   i, j in {1, ..., seq_len}

    Returns
    -------
    filters : np.ndarray
        Shape (num_filters, seq_len), ordered by descending eigenvalue.
    """
    if num_filters > seq_len:
        raise ValueError(f"num_filters ({num_filters}) cannot exceed seq_len ({seq_len})")

    idx = np.arange(1, seq_len + 1, dtype=np.float64)
    s = idx[:, None] + idx[None, :]
    hankel = 2.0 / (s ** 3 - s)

    eigvals, eigvecs = np.linalg.eigh(hankel)
    top_vals = np.maximum(eigvals[-num_filters:][::-1], 0.0)
    top_vecs = eigvecs[:, -num_filters:][:, ::-1]  # (seq_len, num_filters)

    if scale_quarter:
        filters = top_vecs * (top_vals ** 0.25)[None, :]
    else:
        filters = top_vecs

    return filters.T.astype(np.float32)  # (num_filters, seq_len)


class STUBranch(nn.Module):
    """
    Quantization-friendly Spectral Transform Unit (STU) branch for short sequences.

    Instead of FFT convolution (which adds overhead at L=128 and breaks PyTorch's
    fbgemm INT8 QAT flow), the frozen Hankel filters are stored as a grouped 1D
    convolution kernel. Pointwise 1x1 convolutions implement the learned mode-mixing
    matrices M_k (and optional nonlinearity).
    """

    def __init__(
        self,
        in_channels: int = len(CHANNELS),
        out_channels: int = 4,
        seq_len: int = WINDOW_SIZE,
        num_filters: int = 12,
        hidden_dim: int | None = 16,
        causal: bool = True,
        use_neg_branch: bool = False,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.seq_len = seq_len
        self.num_filters = num_filters
        self.hidden_dim = hidden_dim
        self.causal = causal
        self.use_neg_branch = use_neg_branch

        # Precompute fixed Hankel eigenvectors: (K, L)
        filters = build_hankel_filters(seq_len=seq_len, num_filters=num_filters, scale_quarter=True)

        if causal:
            # Flip for Conv1d cross-correlation so left-padded input computes causal convolution:
            #   y[t] = sum_{tau=0}^{L-1} phi[tau] * x[t - tau]
            kernel_base = np.ascontiguousarray(filters[:, ::-1])
            self.pad_left = seq_len - 1
            self.pad_right = 0
        else:
            # True zero-phase symmetric centered filter inside a fixed offline window:
            # Hankel eigenvectors peak near tau=0, so mirror around center index so
            # phi_k[0] aligns directly with x[t] (matching conv_large's symmetric padding).
            center = (seq_len - 1) // 2
            lags = np.abs(np.arange(seq_len) - center)
            kernel_base = np.ascontiguousarray(filters[:, lags])
            self.pad_left = center
            self.pad_right = seq_len - 1 - center

        # Repeat per input channel for depthwise-grouped filtering: (C * K, 1, L)
        kernel = np.tile(kernel_base, (in_channels, 1))[:, None, :]

        # Frozen spectral filter bank as a standard Conv1d (fbgemm INT8 compatible)
        self.spectral_conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=in_channels * num_filters,
            kernel_size=seq_len,
            stride=1,
            padding=0,
            groups=in_channels,
            bias=False,
        )
        with torch.no_grad():
            self.spectral_conv.weight.copy_(torch.from_numpy(kernel))
        self.spectral_conv.weight.requires_grad_(False)

        # Optional alternating-sign branch for negative real eigenvalues (Agarwal et al., 2024)
        proj_in = in_channels * num_filters * (2 if use_neg_branch else 1)
        if use_neg_branch:
            signs = torch.tensor([1.0 if i % 2 == 0 else -1.0 for i in range(seq_len)], dtype=torch.float32)
            self.register_buffer("alt_signs", signs.view(1, 1, seq_len))
            self.mul_sign_in = FloatFunctional()
            self.mul_sign_out = FloatFunctional()
            self.cat_branches = FloatFunctional()
            self.sign_quant = QuantStub()
            self.spectral_conv_neg = nn.Conv1d(
                in_channels=in_channels,
                out_channels=in_channels * num_filters,
                kernel_size=seq_len,
                stride=1,
                padding=0,
                groups=in_channels,
                bias=False,
            )
            with torch.no_grad():
                self.spectral_conv_neg.weight.copy_(torch.from_numpy(kernel))
            self.spectral_conv_neg.weight.requires_grad_(False)

        # Explicit ZeroPad module keeps quantization observers happy inside prepare_qat/convert
        self.pad = nn.ConstantPad1d((self.pad_left, self.pad_right), 0.0)

        # Learned mode mixing: M_k projections
        if hidden_dim is not None and hidden_dim > 0:
            self.proj = nn.Sequential(
                nn.Conv1d(proj_in, hidden_dim, kernel_size=1),
                nn.ReLU(),
                nn.Conv1d(hidden_dim, out_channels, kernel_size=1),
            )
        else:
            self.proj = nn.Sequential(
                nn.Conv1d(proj_in, out_channels, kernel_size=1),
            )

    def _apply_filter(self, x: torch.Tensor, conv: nn.Conv1d) -> torch.Tensor:
        if x.size(-1) != self.seq_len:
            raise ValueError(f"Expected sequence length {self.seq_len}, got {x.size(-1)}")
        x_pad = self.pad(x)
        return conv(x_pad)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u_pos = self._apply_filter(x, self.spectral_conv)
        if self.use_neg_branch:
            # Convolving with (-1)^t * phi_k[t] equals: (-1)^t * ( ((-1)^tau * x[tau]) * phi_k )[t]
            s_q = self.sign_quant(self.alt_signs)
            x_neg = self.mul_sign_in.mul(x, s_q)
            u_neg = self._apply_filter(x_neg, self.spectral_conv_neg)
            u_neg = self.mul_sign_out.mul(u_neg, s_q)
            u = self.cat_branches.cat([u_pos, u_neg], dim=1)
        else:
            u = u_pos
        return self.proj(u)


class TelemetryHybridEncoder(nn.Module):
    """
    Hybrid Multi-Scale Encoder:
      - conv_small (3x Conv1d, k=5): preserves sharp local transients (Brake, nGear, Throttle cliffs)
      - stu_branch (frozen Hankel spectral filters + 1x1 mixing): full-window inertial context
    """

    def __init__(
        self,
        in_channels: int = len(CHANNELS),
        latent_channels: int = 4,
        seq_len: int = WINDOW_SIZE,
        num_filters: int = 12,
        stu_hidden_dim: int | None = 16,
        causal: bool = True,
        use_neg_branch: bool = False,
    ):
        super().__init__()
        self.quant = QuantStub()

        # High-frequency transient path (matches TelemetryCNNEncoder.conv_small)
        self.conv_small = nn.Sequential(
            nn.Conv1d(in_channels, 16, kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            nn.Conv1d(32, latent_channels, kernel_size=5, stride=1, padding=2),
        )

        # Global spectral context path (replaces conv_large)
        self.stu_branch = STUBranch(
            in_channels=in_channels,
            out_channels=latent_channels,
            seq_len=seq_len,
            num_filters=num_filters,
            hidden_dim=stu_hidden_dim,
            causal=causal,
            use_neg_branch=use_neg_branch,
        )

        self.add = FloatFunctional()
        self.relu = nn.ReLU()
        self.dequant = DeQuantStub()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.quant(x)
        out_s = self.conv_small(x)
        out_stu = self.stu_branch(x)
        out = self.add.add(out_s, out_stu)
        out = self.relu(out)
        out = self.dequant(out)
        return out


class TelemetryHybridAutoencoder(nn.Module):
    """
    Hybrid STU-Encoder + existing Physics-Bounded CNN Decoder.
    Reusing TelemetryCNNDecoder isolates the encoder change for a clean A/B comparison.
    """

    def __init__(
        self,
        latent_channels: int = 4,
        seq_len: int = WINDOW_SIZE,
        num_filters: int = 12,
        stu_hidden_dim: int | None = 16,
        causal: bool = True,
        use_neg_branch: bool = False,
    ):
        super().__init__()
        self.encoder = TelemetryHybridEncoder(
            in_channels=len(CHANNELS),
            latent_channels=latent_channels,
            seq_len=seq_len,
            num_filters=num_filters,
            stu_hidden_dim=stu_hidden_dim,
            causal=causal,
            use_neg_branch=use_neg_branch,
        )
        self.decoder = TelemetryCNNDecoder(latent_channels=latent_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        latent = self.encoder(x)
        reconstructed = self.decoder(latent)
        return reconstructed

    def fuse_model(self, is_qat: bool = False):
        import torch.ao.quantization as quant

        fuse_fn = quant.fuse_modules_qat if is_qat else quant.fuse_modules
        fuse_fn(self.encoder.conv_small, [["0", "1"], ["2", "3"]], inplace=True)
        if self.encoder.stu_branch.hidden_dim is not None and self.encoder.stu_branch.hidden_dim > 0:
            fuse_fn(self.encoder.stu_branch.proj, [["0", "1"]], inplace=True)
        fuse_fn(self.decoder.deconv_small, [["0", "1"], ["2", "3"]], inplace=True)
        fuse_fn(self.decoder.deconv_large, [["0", "1"], ["2", "3"]], inplace=True)
