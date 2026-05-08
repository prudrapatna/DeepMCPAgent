"""
V-JEPA2 adapted to multimodal physiological time series (PPG + accelerometer).

V-JEPA2 (Assran et al., 2025) is a self-supervised video understanding method
that trains a context encoder to predict *latent representations* of masked
spatiotemporal regions — never raw pixels.  The prediction targets are produced
by a momentum (EMA) copy of the context encoder, making the objective inherently
stable without a contrastive term or explicit negative pairs.

Adaptation to 1D physiological signals
---------------------------------------
| V-JEPA2 concept        | This module                                       |
|------------------------|---------------------------------------------------|
| Space-time tube        | 1D temporal patch (Conv1d, stride = patch_size)   |
| Spatial + temporal dim | Single temporal dimension                         |
| RGB frame channels     | PPG channel(s) + 3-axis accelerometer             |
| Multi-block mask       | Contiguous temporal block mask (same principle)   |
| Context encoder (ViT)  | ViT1D applied to unmasked context patches only    |
| Target encoder (EMA)   | EMA copy of context encoder, applied to ALL patches|
| Predictor (narrow ViT) | JEPAPredictor — context reps + mask tokens → pred |
| Loss (smooth-L1)       | smooth_l1_loss on normalised latent representations|

Training loop sketch
--------------------
    for ppg, accel in dataloader:
        out = model(ppg, accel)
        out["loss"].backward()
        optimizer.step()
        model.update_target_encoder(ema_decay)  # after every step
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .backbone import ViT1D
from .embedding import MultimodalPatchEmbed
from .masking import MaskingConfig, TemporalBlockMasker, gather_tokens


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class VJEPA2Config:
    # --- Signal properties --------------------------------------------------
    ppg_channels: int = 1
    accel_channels: int = 3
    # Samples per patch.  At 25 Hz → patch_size=25 gives 1 patch per second.
    patch_size: int = 25
    # Total samples per training window (e.g. 500 = 20 s at 25 Hz).
    window_size: int = 500

    # --- Context encoder (full-size ViT-1D) ---------------------------------
    embed_dim: int = 768
    encoder_depth: int = 12
    encoder_heads: int = 12
    encoder_mlp_ratio: float = 4.0
    encoder_drop: float = 0.0

    # --- Predictor (narrow ViT-1D) ------------------------------------------
    pred_dim: int = 384
    pred_depth: int = 6
    pred_heads: int = 6

    # --- EMA target encoder -------------------------------------------------
    ema_decay: float = 0.996

    # --- Masking ------------------------------------------------------------
    masking: MaskingConfig = field(default_factory=MaskingConfig)

    # --- Loss ---------------------------------------------------------------
    loss_beta: float = 1.0   # smooth-L1 beta; 0 → MAE, large → MSE


# ---------------------------------------------------------------------------
# Predictor
# ---------------------------------------------------------------------------


class JEPAPredictor(nn.Module):
    """
    Narrow Transformer that predicts target representations in latent space.

    The predictor receives:
      - Context representations (from the context encoder) at context positions.
      - Learnable mask tokens at target positions.

    It interleaves these in temporal order, runs a narrow Transformer, then
    extracts and projects the outputs at target positions.

    This is a direct 1D adaptation of the V-JEPA2 predictor.
    """

    def __init__(
        self,
        context_dim: int,
        pred_dim: int,
        depth: int,
        num_heads: int,
        out_dim: int,
    ) -> None:
        super().__init__()
        # Project context encoder dimension → predictor dimension
        self.in_proj = nn.Linear(context_dim, pred_dim)
        # Single shared mask token; broadcast to (B, num_target, pred_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, pred_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        self.backbone = ViT1D(embed_dim=pred_dim, depth=depth, num_heads=num_heads)
        # Project predictor output → same dimension as target encoder output
        self.out_proj = nn.Linear(pred_dim, out_dim)

    def forward(
        self,
        ctx_tokens: Tensor,   # (B, K_ctx, context_dim)
        ctx_ids: Tensor,      # (B, K_ctx)  — temporal positions of context tokens
        tgt_ids: Tensor,      # (B, K_tgt)  — temporal positions to predict
    ) -> Tensor:
        """
        Returns predicted representations at target positions: (B, K_tgt, out_dim).
        """
        B = ctx_tokens.shape[0]
        K_ctx = ctx_ids.shape[1]
        K_tgt = tgt_ids.shape[1]

        ctx = self.in_proj(ctx_tokens)                          # (B, K_ctx, pred_dim)
        tgt = self.mask_token.expand(B, K_tgt, -1).clone()     # (B, K_tgt, pred_dim)

        # Assemble context + mask tokens, then sort by original temporal position
        all_ids = torch.cat([ctx_ids, tgt_ids], dim=1)          # (B, K_ctx+K_tgt)
        all_tok = torch.cat([ctx, tgt], dim=1)                  # (B, K_ctx+K_tgt, D)

        sort_order = all_ids.argsort(dim=1)                     # (B, total)
        D = all_tok.shape[2]
        seq = torch.gather(all_tok, 1, sort_order.unsqueeze(-1).expand(-1, -1, D))

        seq = self.backbone(seq)                                 # (B, total, pred_dim)

        # Recover positions of the target tokens in the sorted sequence
        inv_order = sort_order.argsort(dim=1)                   # inverse permutation
        # Target tokens were placed at indices [K_ctx:] in all_tok before sorting
        tgt_seq_pos = inv_order[:, K_ctx:]                      # (B, K_tgt)
        pred = torch.gather(seq, 1, tgt_seq_pos.unsqueeze(-1).expand(-1, -1, seq.shape[-1]))

        return self.out_proj(pred)                               # (B, K_tgt, out_dim)


# ---------------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------------


class VJEPA2TimeSeries(nn.Module):
    """
    V-JEPA2 self-supervised model for PPG + accelerometer time series.

    Components
    ----------
    patch_embed      : MultimodalPatchEmbed — tokenises raw signals
    context_encoder  : ViT1D  — encodes visible (context) tokens
    target_encoder   : ViT1D  — EMA copy of context_encoder; no grad; encodes all tokens
    predictor        : JEPAPredictor — predicts target representations from context

    Training objective
    ------------------
    The predictor output at target positions is compared against the (stop-gradient)
    target encoder output at those positions using smooth-L1 loss.  Target
    representations are layer-normalised before comparison, following V-JEPA2.

    Usage
    -----
        cfg   = VJEPA2Config()
        model = VJEPA2TimeSeries(cfg).cuda()

        for step, (ppg, accel) in enumerate(loader):
            ppg, accel = ppg.cuda(), accel.cuda()
            out = model(ppg, accel)
            out["loss"].backward()
            optimizer.step()
            optimizer.zero_grad()
            # EMA decay can be scheduled; here we use the fixed value from cfg
            model.update_target_encoder(cfg.ema_decay)
    """

    def __init__(self, cfg: VJEPA2Config) -> None:
        super().__init__()
        self.cfg = cfg

        self.patch_embed = MultimodalPatchEmbed(
            ppg_channels=cfg.ppg_channels,
            accel_channels=cfg.accel_channels,
            patch_size=cfg.patch_size,
            embed_dim=cfg.embed_dim,
        )

        self.context_encoder = ViT1D(
            embed_dim=cfg.embed_dim,
            depth=cfg.encoder_depth,
            num_heads=cfg.encoder_heads,
            mlp_ratio=cfg.encoder_mlp_ratio,
            drop=cfg.encoder_drop,
        )

        # Target encoder: EMA copy, frozen — do NOT include in optimizer param groups
        self.target_encoder: ViT1D = copy.deepcopy(self.context_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)

        self.predictor = JEPAPredictor(
            context_dim=cfg.embed_dim,
            pred_dim=cfg.pred_dim,
            depth=cfg.pred_depth,
            num_heads=cfg.pred_heads,
            out_dim=cfg.embed_dim,
        )

        self.masker = TemporalBlockMasker(cfg.masking)

    # ------------------------------------------------------------------
    # EMA update (call after every optimizer step)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def update_target_encoder(self, decay: float | None = None) -> None:
        """Exponential moving average update of the target encoder weights."""
        tau = decay if decay is not None else self.cfg.ema_decay
        for p_ctx, p_tgt in zip(
            self.context_encoder.parameters(),
            self.target_encoder.parameters(),
        ):
            p_tgt.data.mul_(tau).add_(p_ctx.data, alpha=1.0 - tau)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, ppg: Tensor, accel: Tensor) -> dict[str, Tensor]:
        """
        Args:
            ppg:   (B, ppg_channels, T)
            accel: (B, accel_channels, T)

        Returns:
            dict with keys:
              "loss"   — scalar training loss
              "pred"   — (B, K_tgt, embed_dim) predictor output
              "target" — (B, K_tgt, embed_dim) normalised target representations
        """
        B = ppg.shape[0]

        # 1. Tokenise all patches from both modalities
        tokens = self.patch_embed(ppg, accel)   # (B, 2N, D)
        N = tokens.shape[1]

        # 2. Sample context / target indices
        ctx_ids, tgt_ids = self.masker(B, N, ppg.device)

        # 3. Context encoder on visible (context) patches only
        ctx_tokens = gather_tokens(tokens, ctx_ids)      # (B, K_ctx, D)
        ctx_reps = self.context_encoder(ctx_tokens)       # (B, K_ctx, D)

        # 4. Target encoder on ALL patches (no gradient flows back)
        with torch.no_grad():
            all_reps = self.target_encoder(tokens)        # (B, 2N, D)

        tgt_reps = gather_tokens(all_reps, tgt_ids)      # (B, K_tgt, D)

        # 5. Predictor: context reps + mask tokens → predicted target reps
        pred = self.predictor(ctx_reps, ctx_ids, tgt_ids)  # (B, K_tgt, D)

        # 6. Normalise target representations (as in V-JEPA2 Appendix B)
        tgt_norm = F.layer_norm(tgt_reps, [tgt_reps.shape[-1]])

        # 7. Smooth-L1 loss between prediction and stop-gradient targets
        loss = F.smooth_l1_loss(pred, tgt_norm.detach(), beta=self.cfg.loss_beta)

        return {"loss": loss, "pred": pred, "target": tgt_norm}

    # ------------------------------------------------------------------
    # Inference helpers
    # ------------------------------------------------------------------

    @torch.no_grad()
    def encode(self, ppg: Tensor, accel: Tensor) -> Tensor:
        """
        Encode a batch of windows into a single global representation vector.

        Applies the context encoder to *all* tokens (no masking) and returns
        the mean-pooled representation.  Suitable for downstream tasks such as
        heart-rate estimation, activity recognition, or anomaly detection.

        Args:
            ppg:   (B, ppg_channels, T)
            accel: (B, accel_channels, T)

        Returns:
            (B, embed_dim)
        """
        tokens = self.patch_embed(ppg, accel)    # (B, 2N, D)
        reps = self.context_encoder(tokens)       # (B, 2N, D)
        return reps.mean(dim=1)                   # (B, D)
