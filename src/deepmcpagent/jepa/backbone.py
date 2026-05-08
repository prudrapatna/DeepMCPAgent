"""
1D Vision Transformer (ViT-1D) backbone for physiological time series.

A standard pre-norm Transformer encoder that operates on a sequence of patch
tokens (B, N, D) produced by MultimodalPatchEmbed.  The same architecture is
shared by the context encoder (full depth), target encoder (EMA copy), and the
JEPA predictor (narrower configuration).

No CLS token, no patch embedding — this module is purely the Transformer stack.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class Attention(nn.Module):
    """Multi-head self-attention with optional key/query scaling."""

    def __init__(self, dim: int, num_heads: int, attn_drop: float = 0.0) -> None:
        super().__init__()
        assert dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, 3 * dim, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(attn_drop)

    def forward(self, x: Tensor, key_padding_mask: Optional[Tensor] = None) -> Tensor:
        B, N, C = x.shape
        H = self.num_heads

        qkv = self.qkv(x).reshape(B, N, 3, H, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # each (B, H, N, head_dim)

        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B, H, N, N)

        if key_padding_mask is not None:
            # key_padding_mask: (B, N) True = ignore
            attn = attn.masked_fill(key_padding_mask[:, None, None, :], float("-inf"))

        attn = self.attn_drop(F.softmax(attn, dim=-1))
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(out)


class MLP(nn.Module):
    """Position-wise feed-forward network with GELU activation."""

    def __init__(self, dim: int, mlp_ratio: float = 4.0, drop: float = 0.0) -> None:
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden, dim)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x: Tensor) -> Tensor:
        return self.drop2(self.fc2(self.drop1(self.act(self.fc1(x)))))


class TransformerBlock(nn.Module):
    """Pre-norm Transformer block (LayerNorm before attention and FFN)."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads, attn_drop=drop)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, mlp_ratio, drop)

    def forward(
        self, x: Tensor, key_padding_mask: Optional[Tensor] = None
    ) -> Tensor:
        x = x + self.attn(self.norm1(x), key_padding_mask=key_padding_mask)
        x = x + self.mlp(self.norm2(x))
        return x


class ViT1D(nn.Module):
    """
    1D Vision Transformer encoder.

    Accepts a pre-embedded token sequence of shape (B, N, embed_dim) and
    returns contextualised representations of the same shape.

    Args:
        embed_dim:  Token / model dimension.
        depth:      Number of Transformer blocks.
        num_heads:  Attention heads per block.
        mlp_ratio:  FFN hidden dim multiplier.
        drop:       Dropout probability for attention weights and FFN.
    """

    def __init__(
        self,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [TransformerBlock(embed_dim, num_heads, mlp_ratio, drop) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(
        self, x: Tensor, key_padding_mask: Optional[Tensor] = None
    ) -> Tensor:
        for blk in self.blocks:
            x = blk(x, key_padding_mask=key_padding_mask)
        return self.norm(x)

    def forward_features(self, x: Tensor) -> Tensor:
        """Return per-token representations (same as forward, kept for API clarity)."""
        return self.forward(x)

    def forward_pool(self, x: Tensor) -> Tensor:
        """Return a single global vector via mean pooling over the token dimension."""
        return self.forward(x).mean(dim=1)
