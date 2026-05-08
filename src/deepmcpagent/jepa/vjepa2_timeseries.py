"""
V-JEPA2.1 adapted to multimodal physiological time series (PPG + accelerometer).

V-JEPA2 (Assran et al., 2025) is a self-supervised video understanding method
that trains a context encoder to predict *latent representations* of masked
spatiotemporal regions — never raw pixels.  The prediction targets are produced
by a momentum (EMA) copy of the context encoder.

V-JEPA2.1 additions
--------------------
The key upgrade over V-JEPA2 is **Gaussian probabilistic prediction** for
collapse prevention:

  1. The predictor now has two output heads:
       μ        (mean)         — the expected target representation
       log σ²   (log-variance) — per-dimension uncertainty

  2. Loss = Gaussian NLL = ½ · [(z_target - μ)² · exp(-log σ²) + log σ²]
     The log σ² term prevents the model from trivially setting σ² → ∞ to
     zero out the squared error.  Accurate predictions (small σ²) are only
     possible with informative context representations, so collapse is costly.

  3. VICReg variance regularisation is applied to the batch of mean-pooled
     context representations, ensuring no embedding dimension dies (std → 0).

Adaptation to 1D physiological signals
---------------------------------------
| V-JEPA2.1 concept      | This module                                       |
|------------------------|---------------------------------------------------|
| Space-time tube        | 1D temporal patch (Conv1d, stride = patch_size)   |
| RGB frame channels     | PPG channel(s) + 3-axis accelerometer             |
| Multi-block mask       | Contiguous temporal block mask                    |
| Context encoder (ViT)  | ViT1D on unmasked context patches only            |
| Target encoder (EMA)   | EMA copy, applied to ALL patches, no grad         |
| Gaussian predictor     | GaussianJEPAPredictor → (μ, log σ²) per patch     |
| Loss                   | Gaussian NLL + VICReg variance regularisation     |
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .backbone import ViT1D
from .collapse import gaussian_nll, vicreg_loss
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

    # --- Gaussian predictor (narrow ViT-1D + dual output head) --------------
    pred_dim: int = 384
    pred_depth: int = 6
    pred_heads: int = 6
    # Clamp predicted log-variance to this range for numerical stability
    log_var_min: float = -10.0
    log_var_max: float = 10.0

    # --- EMA target encoder -------------------------------------------------
    ema_decay: float = 0.996

    # --- Masking ------------------------------------------------------------
    masking: MaskingConfig = field(default_factory=MaskingConfig)

    # --- Loss weights -------------------------------------------------------
    # NLL loss is always used.  Set vicreg_weight > 0 to add VICReg variance
    # regularisation on the batch of mean-pooled context representations.
    vicreg_weight: float = 1.0      # weight for VICReg collapse regularisation
    vicreg_var_w: float = 25.0      # VICReg variance sub-term weight
    vicreg_cov_w: float = 1.0      # VICReg covariance sub-term weight
    vicreg_gamma: float = 1.0      # target minimum std per embedding dimension


# ---------------------------------------------------------------------------
# Gaussian predictor
# ---------------------------------------------------------------------------


class GaussianJEPAPredictor(nn.Module):
    """
    Narrow Transformer that predicts a **diagonal Gaussian** over target
    patch representations in latent space.

    Two output heads share the same Transformer backbone:
      μ head        → predicted mean for each target patch  (B, K_tgt, embed_dim)
      log_var head  → predicted log σ² for each target patch (B, K_tgt, embed_dim)

    The dual-head design follows V-JEPA2.1's probabilistic extension: the
    log_var head allows the predictor to express uncertainty, and the Gaussian
    NLL loss penalises both overconfident wrong predictions and low-information
    high-variance hedging, naturally pushing the encoder away from collapse.
    """

    def __init__(
        self,
        context_dim: int,
        pred_dim: int,
        depth: int,
        num_heads: int,
        out_dim: int,
        log_var_min: float = -10.0,
        log_var_max: float = 10.0,
    ) -> None:
        super().__init__()
        self.log_var_min = log_var_min
        self.log_var_max = log_var_max

        self.in_proj = nn.Linear(context_dim, pred_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, pred_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        self.backbone = ViT1D(embed_dim=pred_dim, depth=depth, num_heads=num_heads)

        # Shared trunk → two independent linear output heads
        self.mu_proj = nn.Linear(pred_dim, out_dim)
        self.log_var_proj = nn.Linear(pred_dim, out_dim)

        # Initialise log_var head near zero (σ² ≈ 1 at start)
        nn.init.zeros_(self.log_var_proj.bias)
        nn.init.trunc_normal_(self.log_var_proj.weight, std=0.02)

    def forward(
        self,
        ctx_tokens: Tensor,   # (B, K_ctx, context_dim)
        ctx_ids: Tensor,      # (B, K_ctx)
        tgt_ids: Tensor,      # (B, K_tgt)
    ) -> tuple[Tensor, Tensor]:
        """
        Returns:
            mu      : (B, K_tgt, out_dim)   predicted mean
            log_var : (B, K_tgt, out_dim)   predicted log-variance (clamped)
        """
        B = ctx_tokens.shape[0]
        K_ctx = ctx_ids.shape[1]
        K_tgt = tgt_ids.shape[1]

        ctx = self.in_proj(ctx_tokens)
        tgt = self.mask_token.expand(B, K_tgt, -1).clone()

        # Assemble and sort by temporal position
        all_ids = torch.cat([ctx_ids, tgt_ids], dim=1)
        all_tok = torch.cat([ctx, tgt], dim=1)
        sort_order = all_ids.argsort(dim=1)
        D = all_tok.shape[2]
        seq = torch.gather(all_tok, 1, sort_order.unsqueeze(-1).expand(-1, -1, D))

        seq = self.backbone(seq)

        # Extract outputs at target positions
        inv_order = sort_order.argsort(dim=1)
        tgt_seq_pos = inv_order[:, K_ctx:]                      # (B, K_tgt)
        features = torch.gather(
            seq, 1, tgt_seq_pos.unsqueeze(-1).expand(-1, -1, seq.shape[-1])
        )                                                        # (B, K_tgt, pred_dim)

        mu = self.mu_proj(features)
        log_var = self.log_var_proj(features).clamp(self.log_var_min, self.log_var_max)
        return mu, log_var


# ---------------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------------


class VJEPA2TimeSeries(nn.Module):
    """
    V-JEPA2.1 self-supervised model for PPG + accelerometer time series.

    Components
    ----------
    patch_embed      : MultimodalPatchEmbed — tokenises raw signals
    context_encoder  : ViT1D  — encodes visible (context) tokens
    target_encoder   : ViT1D  — EMA copy; no grad; produces prediction targets
    predictor        : GaussianJEPAPredictor — outputs (μ, log σ²) per target

    Loss
    ----
    L = L_nll + vicreg_weight · L_vicreg

    L_nll    = Gaussian NLL between (μ, σ²) and stop-grad target representations
    L_vicreg = VICReg variance + covariance terms on batch context representations
               (prevents individual embedding dimensions from collapsing)

    Usage
    -----
        cfg   = VJEPA2Config()
        model = VJEPA2TimeSeries(cfg).cuda()

        for ppg, accel in loader:
            out = model(ppg.cuda(), accel.cuda())
            out["loss"].backward()
            optimizer.step(); optimizer.zero_grad()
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

        self.target_encoder: ViT1D = copy.deepcopy(self.context_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)

        self.predictor = GaussianJEPAPredictor(
            context_dim=cfg.embed_dim,
            pred_dim=cfg.pred_dim,
            depth=cfg.pred_depth,
            num_heads=cfg.pred_heads,
            out_dim=cfg.embed_dim,
            log_var_min=cfg.log_var_min,
            log_var_max=cfg.log_var_max,
        )

        self.masker = TemporalBlockMasker(cfg.masking)

    # ------------------------------------------------------------------
    # EMA update
    # ------------------------------------------------------------------

    @torch.no_grad()
    def update_target_encoder(self, decay: float | None = None) -> None:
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
              "loss"        — total training loss (NLL + VICReg)
              "nll_loss"    — Gaussian NLL at target positions
              "vicreg_loss" — VICReg collapse-prevention regulariser
              "mu"          — (B, K_tgt, D) predicted means
              "log_var"     — (B, K_tgt, D) predicted log-variances
              "target"      — (B, K_tgt, D) normalised target representations
        """
        cfg = self.cfg
        B = ppg.shape[0]

        # 1. Tokenise
        tokens = self.patch_embed(ppg, accel)       # (B, 2N, D)
        N = tokens.shape[1]

        # 2. Sample context / target indices
        ctx_ids, tgt_ids = self.masker(B, N, ppg.device)

        # 3. Context encoder on visible patches
        ctx_tokens = gather_tokens(tokens, ctx_ids)  # (B, K_ctx, D)
        ctx_reps = self.context_encoder(ctx_tokens)   # (B, K_ctx, D)

        # 4. Target encoder on all patches (no gradient)
        with torch.no_grad():
            all_reps = self.target_encoder(tokens)    # (B, 2N, D)

        tgt_reps = gather_tokens(all_reps, tgt_ids)  # (B, K_tgt, D)
        # Normalise targets (as in V-JEPA2 Appendix B)
        tgt_norm = F.layer_norm(tgt_reps, [tgt_reps.shape[-1]])

        # 5. Gaussian predictor → (μ, log σ²)
        mu, log_var = self.predictor(ctx_reps, ctx_ids, tgt_ids)

        # 6. Gaussian NLL loss
        nll = gaussian_nll(mu, log_var, tgt_norm.detach())

        # 7. VICReg collapse prevention on mean-pooled context representations
        ctx_pooled = ctx_reps.mean(dim=1)             # (B, D)
        vc_loss = vicreg_loss(
            ctx_pooled,
            var_weight=cfg.vicreg_var_w,
            cov_weight=cfg.vicreg_cov_w,
            gamma=cfg.vicreg_gamma,
        )

        total = nll + cfg.vicreg_weight * vc_loss

        return {
            "loss": total,
            "nll_loss": nll,
            "vicreg_loss": vc_loss,
            "mu": mu,
            "log_var": log_var,
            "target": tgt_norm,
        }

    # ------------------------------------------------------------------
    # Inference helpers
    # ------------------------------------------------------------------

    @torch.no_grad()
    def encode(self, ppg: Tensor, accel: Tensor) -> Tensor:
        """
        Encode a batch of windows into global mean-pooled representations.

        No masking applied — all tokens are passed to the encoder.

        Args:
            ppg:   (B, ppg_channels, T)
            accel: (B, accel_channels, T)

        Returns:
            (B, embed_dim)
        """
        tokens = self.patch_embed(ppg, accel)
        reps = self.context_encoder(tokens)
        return reps.mean(dim=1)

    @torch.no_grad()
    def predict_distribution(
        self,
        ppg: Tensor,
        accel: Tensor,
        mask_ratio: float = 0.5,
    ) -> tuple[Tensor, Tensor]:
        """
        Predict the Gaussian distribution over representations in a masked region.

        Useful for uncertainty-aware downstream tasks (anomaly detection,
        confidence-aware heart-rate estimation).

        Args:
            ppg, accel : as in forward()
            mask_ratio : fraction of patches to treat as target (masked)

        Returns:
            mu      : (B, K_tgt, embed_dim)
            sigma   : (B, K_tgt, embed_dim)  standard deviation (not log-variance)
        """
        from .masking import MaskingConfig, TemporalBlockMasker

        tmp_masker = TemporalBlockMasker(
            MaskingConfig(
                context_mask_ratio=1.0 - mask_ratio,
                num_target_blocks=2,
                target_block_size_ratio=mask_ratio / 2,
            )
        )
        tokens = self.patch_embed(ppg, accel)
        N = tokens.shape[1]
        ctx_ids, tgt_ids = tmp_masker(ppg.shape[0], N, ppg.device)

        ctx_tokens = gather_tokens(tokens, ctx_ids)
        ctx_reps = self.context_encoder(ctx_tokens)
        mu, log_var = self.predictor(ctx_reps, ctx_ids, tgt_ids)
        sigma = torch.exp(0.5 * log_var)
        return mu, sigma
