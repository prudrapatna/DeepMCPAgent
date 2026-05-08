"""
Multimodal patch embedding for PPG and accelerometer time series.

Adapts V-JEPA2's spatiotemporal tube embedding to 1D physiological signals.
PPG and accelerometer streams are embedded separately via Conv1d patch projections,
then augmented with learnable modality tokens and sinusoidal positional encodings.
The two patch sequences are concatenated, giving a unified token sequence any
Transformer backbone can consume.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch import Tensor


class PatchEmbed1D(nn.Module):
    """Project one signal modality into patch tokens via a strided 1D convolution.

    Analogous to V-JEPA2's tubelet embedding but for 1D signals.
    """

    def __init__(self, in_channels: int, patch_size: int, embed_dim: int) -> None:
        super().__init__()
        self.patch_size = patch_size
        # kernel_size == stride → non-overlapping patches (same as ViT image patchification)
        self.proj = nn.Conv1d(
            in_channels, embed_dim, kernel_size=patch_size, stride=patch_size, bias=False
        )
        self.norm = nn.LayerNorm(embed_dim)

    def num_patches(self, signal_length: int) -> int:
        return signal_length // self.patch_size

    def forward(self, x: Tensor) -> Tensor:
        # x : (B, C, T)  →  (B, N, D)  where N = T // patch_size
        return self.norm(self.proj(x).transpose(1, 2))


class SinusoidalPosEmbed(nn.Module):
    """Fixed sinusoidal positional embedding for 1D token sequences."""

    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.embed_dim = embed_dim

    def forward(self, n: int, device: torch.device) -> Tensor:
        position = torch.arange(n, device=device, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, self.embed_dim, 2, device=device, dtype=torch.float)
            * (-math.log(10_000.0) / self.embed_dim)
        )
        pe = torch.zeros(n, self.embed_dim, device=device)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)  # (1, N, D)


class MultimodalPatchEmbed(nn.Module):
    """
    Joint patch embedding for PPG + accelerometer signals.

    Each modality is projected by an independent Conv1d patchifier, then receives:
      1. A learnable modality token (broadcast across the temporal axis) so the
         Transformer can distinguish PPG tokens from accelerometer tokens.
      2. A shared sinusoidal positional encoding so temporal order is preserved.

    The PPG and accelerometer token sequences are concatenated along the patch
    dimension, yielding a token matrix of shape (B, 2*N, embed_dim).

    Args:
        ppg_channels:   Number of PPG signal channels (1 for single-wavelength,
                        2 for red + IR, etc.).
        accel_channels: Number of accelerometer axes (typically 3 for x, y, z).
        patch_size:     Number of raw samples per patch.  At 25 Hz a patch_size
                        of 25 gives one patch per second.
        embed_dim:      Token embedding dimension shared across both modalities.
    """

    def __init__(
        self,
        ppg_channels: int,
        accel_channels: int,
        patch_size: int,
        embed_dim: int,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim

        self.ppg_embed = PatchEmbed1D(ppg_channels, patch_size, embed_dim)
        self.accel_embed = PatchEmbed1D(accel_channels, patch_size, embed_dim)
        self.pos_embed = SinusoidalPosEmbed(embed_dim)

        # Learnable modality bias vectors — distinguish PPG from accelerometer tokens
        self.ppg_mod = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.accel_mod = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.ppg_mod, std=0.02)
        nn.init.trunc_normal_(self.accel_mod, std=0.02)

    def num_patches(self, signal_length: int) -> int:
        """Total tokens for ONE sample: 2 × (signal_length // patch_size)."""
        return 2 * (signal_length // self.patch_size)

    def forward(self, ppg: Tensor, accel: Tensor) -> Tensor:
        """
        Args:
            ppg:   (B, ppg_channels, T)
            accel: (B, accel_channels, T)  — must share the same T as ppg

        Returns:
            tokens: (B, 2*N, embed_dim)  [PPG patches || accel patches]
        """
        ppg_tok = self.ppg_embed(ppg)      # (B, N, D)
        accel_tok = self.accel_embed(accel)  # (B, N, D)

        N = ppg_tok.shape[1]
        pos = self.pos_embed(N, ppg.device)  # (1, N, D)

        ppg_tok = ppg_tok + pos + self.ppg_mod
        accel_tok = accel_tok + pos + self.accel_mod

        return torch.cat([ppg_tok, accel_tok], dim=1)  # (B, 2N, D)
