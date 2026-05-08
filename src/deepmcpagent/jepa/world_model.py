"""
Le World Model adapted for physiological time series (PPG + accelerometer).

Background
----------
LeCun's "A Path Towards Autonomous Machine Intelligence" (2022) proposes a
hierarchical world model architecture based on JEPA (Joint Embedding Predictive
Architecture): all prediction happens in *latent representation space* rather
than raw signal space.  This avoids the impossible pixel-reconstruction problem
and forces the model to learn abstract, action-relevant features.

Adaptation to physiological signals
-------------------------------------
Physiological time series exhibit two natural timescales:

  LOCAL (cardiac scale, ~0.4–2 s / 10–50 patches at 25 Hz):
    Beat-to-beat dynamics — heart rate, HRV, pulse morphology variations.
    The *local dynamics predictor* predicts the next window's latent state
    from the current one.

  GLOBAL (activity scale, seconds to minutes):
    Activity transitions, posture changes, circadian rhythms.
    The *global state encoder* aggregates a short history of local states
    into a compact activity-level representation.  The *global dynamics
    predictor* propagates this representation forward in time.

Gaussian collapse prevention (Le World Model update)
-----------------------------------------------------
Both dynamics predictors output a **diagonal Gaussian** N(μ, diag(σ²)) over
the next latent state, and training minimises Gaussian NLL instead of L2/smooth-L1:

  L_local  = GaussNLL(μ_local,  log σ²_local,  sg(enc(x_{t+1})))
  L_global = GaussNLL(μ_global, log σ²_global, sg(enc_global(z_{t+H..})))

The log σ² term prevents collapse: if the encoder maps all windows to the same
vector, the predictor cannot reduce σ² without paying a penalty, so it must
produce informative state representations.  VICReg variance regularisation is
additionally applied to the batch of per-window state vectors.

Downstream tasks enabled by this world model
--------------------------------------------
  • Heart rate / SpO2 estimation    (fine-tune on labelled windows)
  • Activity recognition            (linear probe on global state)
  • Anomaly detection (arrhythmia)  (high predicted σ² → uncertainty signal)
  • Sleep stage classification      (global state sequence → LSTM)
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .backbone import ViT1D, TransformerBlock
from .collapse import gaussian_nll, vicreg_loss
from .embedding import MultimodalPatchEmbed
from .masking import MaskingConfig, TemporalBlockMasker, gather_tokens


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class WorldModelConfig:
    # --- Signal properties --------------------------------------------------
    ppg_channels: int = 1
    accel_channels: int = 3
    patch_size: int = 25        # samples per patch (25 Hz → 1 patch/s)
    window_size: int = 500      # samples per single context window (20 s)

    # --- Per-window state encoder (ViT-1D) -----------------------------------
    embed_dim: int = 512
    encoder_depth: int = 8
    encoder_heads: int = 8
    encoder_mlp_ratio: float = 4.0
    encoder_drop: float = 0.0

    # Dimension of the pooled per-window latent state vector
    state_dim: int = 256

    # --- Local dynamics predictor (one-step) --------------------------------
    local_pred_hidden: int = 256
    local_pred_depth: int = 2    # number of Transformer blocks

    # --- Global state encoder (aggregates a history of local states) --------
    history_len: int = 8         # number of past windows to aggregate
    global_enc_dim: int = 256
    global_enc_depth: int = 4
    global_enc_heads: int = 4

    # --- Global dynamics predictor (multi-step) -----------------------------
    global_pred_hidden: int = 256
    global_pred_depth: int = 2
    prediction_horizon: int = 4  # how many windows ahead to predict globally

    # --- EMA target encoder -------------------------------------------------
    ema_decay: float = 0.996

    # --- Optional action conditioning (activity class label) ----------------
    # Set to 0 to disable.  When >0 an embedding table is added and action
    # embeddings are added to the dynamics predictor input.
    num_activity_classes: int = 0
    action_embed_dim: int = 64

    # --- JEPA masking for within-window SSL (same as V-JEPA2) ---------------
    masking: MaskingConfig = field(default_factory=lambda: MaskingConfig(
        context_mask_ratio=0.25,
        num_target_blocks=2,
        target_block_size_ratio=0.30,
    ))

    # --- Gaussian collapse prevention ---------------------------------------
    # Predicted log σ² is clamped to [log_var_min, log_var_max]
    log_var_min: float = -10.0
    log_var_max: float = 10.0
    # VICReg regularisation on batch state vectors
    vicreg_weight: float = 1.0
    vicreg_var_w: float = 25.0
    vicreg_cov_w: float = 1.0
    vicreg_gamma: float = 1.0    # target min std per state dimension

    # --- Loss weights -------------------------------------------------------
    local_loss_weight: float = 1.0
    global_loss_weight: float = 0.5
    jepa_loss_weight: float = 1.0


# ---------------------------------------------------------------------------
# Local dynamics predictor
# ---------------------------------------------------------------------------


class LocalDynamicsPredictor(nn.Module):
    """
    Gaussian one-step dynamics predictor: z_t → N(μ_{t+1}, diag(σ²_{t+1})).

    Outputs a diagonal Gaussian over the next window's latent state.  Training
    with Gaussian NLL prevents collapse: if all states are identical, σ² must
    be large (penalised by log σ²), so the encoder is forced to be informative.
    Optionally conditioned on an activity-class action embedding.
    """

    def __init__(
        self,
        state_dim: int,
        hidden_dim: int,
        action_dim: int = 0,
        log_var_min: float = -10.0,
        log_var_max: float = 10.0,
    ) -> None:
        super().__init__()
        self.log_var_min = log_var_min
        self.log_var_max = log_var_max
        in_dim = state_dim + action_dim
        self.trunk = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.residual_proj = nn.Linear(state_dim, hidden_dim, bias=False)
        self.mu_head = nn.Linear(hidden_dim, state_dim)
        self.log_var_head = nn.Linear(hidden_dim, state_dim)
        nn.init.zeros_(self.log_var_head.bias)
        nn.init.trunc_normal_(self.log_var_head.weight, std=0.02)

    def forward(
        self, z: Tensor, action: Optional[Tensor] = None
    ) -> tuple[Tensor, Tensor]:
        """
        Args:
            z:      (B, state_dim) current latent state
            action: (B, action_dim) optional action embedding

        Returns:
            mu      : (B, state_dim) predicted mean of next state
            log_var : (B, state_dim) predicted log-variance (clamped)
        """
        inp = torch.cat([z, action], dim=-1) if action is not None else z
        h = self.trunk(inp) + self.residual_proj(z)
        mu = self.mu_head(h)
        log_var = self.log_var_head(h).clamp(self.log_var_min, self.log_var_max)
        return mu, log_var


# ---------------------------------------------------------------------------
# Global state encoder + dynamics predictor
# ---------------------------------------------------------------------------


class GlobalStateEncoder(nn.Module):
    """
    Encode a history of local states into a single global (activity-level) vector.

    Takes a sequence of window-level state vectors [z_{t-H+1}, …, z_t] and
    returns one compact representation via a small Transformer + mean pool.
    """

    def __init__(self, state_dim: int, out_dim: int, depth: int, num_heads: int) -> None:
        super().__init__()
        self.proj = nn.Linear(state_dim, out_dim)
        self.blocks = nn.ModuleList(
            [TransformerBlock(out_dim, num_heads) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, state_seq: Tensor) -> Tensor:
        """
        Args:
            state_seq: (B, H, state_dim) — sequence of H local state vectors

        Returns:
            (B, out_dim) global activity-level representation
        """
        x = self.proj(state_seq)           # (B, H, out_dim)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x).mean(dim=1)    # (B, out_dim)  via mean pooling


class GlobalDynamicsPredictor(nn.Module):
    """
    Gaussian multi-step dynamics predictor for activity-level states.

    Outputs N(μ_{t+H}, diag(σ²_{t+H})) given the current global state g_t.
    Same Gaussian collapse-prevention rationale as LocalDynamicsPredictor.
    """

    def __init__(
        self,
        global_dim: int,
        hidden_dim: int,
        horizon: int,
        action_dim: int = 0,
        log_var_min: float = -10.0,
        log_var_max: float = 10.0,
    ) -> None:
        super().__init__()
        self.horizon = horizon
        self.log_var_min = log_var_min
        self.log_var_max = log_var_max
        in_dim = global_dim + action_dim
        self.trunk = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.residual_proj = nn.Linear(global_dim, hidden_dim, bias=False)
        self.mu_head = nn.Linear(hidden_dim, global_dim)
        self.log_var_head = nn.Linear(hidden_dim, global_dim)
        nn.init.zeros_(self.log_var_head.bias)
        nn.init.trunc_normal_(self.log_var_head.weight, std=0.02)

    def forward(
        self, g: Tensor, action: Optional[Tensor] = None
    ) -> tuple[Tensor, Tensor]:
        """
        Args:
            g:      (B, global_dim) current global state
            action: (B, action_dim) optional

        Returns:
            mu      : (B, global_dim) predicted mean of future global state
            log_var : (B, global_dim) predicted log-variance (clamped)
        """
        inp = torch.cat([g, action], dim=-1) if action is not None else g
        h = self.trunk(inp) + self.residual_proj(g)
        mu = self.mu_head(h)
        log_var = self.log_var_head(h).clamp(self.log_var_min, self.log_var_max)
        return mu, log_var


# ---------------------------------------------------------------------------
# Per-window state projector
# ---------------------------------------------------------------------------


class StateProjector(nn.Module):
    """Map mean-pooled ViT-1D features → compact latent state vector."""

    def __init__(self, embed_dim: int, state_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(embed_dim)
        self.proj = nn.Sequential(
            nn.Linear(embed_dim, state_dim * 2),
            nn.GELU(),
            nn.Linear(state_dim * 2, state_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        # x: (B, embed_dim) — mean-pooled token features
        return self.proj(self.norm(x))


# ---------------------------------------------------------------------------
# Le World Model
# ---------------------------------------------------------------------------


class LeWorldModel(nn.Module):
    """
    Hierarchical JEPA-based latent world model for PPG + accelerometer data.

    This model combines:

    1. *State encoder* (ViT-1D + projector): maps each signal window to a
       compact latent state z_t ∈ ℝ^{state_dim}.

    2. *Local dynamics predictor*: z_t → ẑ_{t+1}.

    3. *Global state encoder*: [z_{t-H+1}, …, z_t] → g_t ∈ ℝ^{global_enc_dim}.

    4. *Global dynamics predictor*: g_t → ĝ_{t+H}.

    5. *JEPA intra-window SSL* (optional): within each window, masked-patch
       prediction using the same JEPA objective as V-JEPA2.

    All training losses operate in latent space (no signal decoder).

    forward() signature
    -------------------
        windows : (B, T_seq, C, T_win) — T_seq consecutive windows, each of
                   shape (C, T_win) = (ppg + accel channels, window_size).
                   Provide at least 2 windows for local prediction; at least
                   history_len + prediction_horizon windows for global.
        actions : (B, T_seq) optional integer activity labels for conditioning.

    The method returns a dict with individual loss components and the full loss.
    """

    def __init__(self, cfg: WorldModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        C = cfg.ppg_channels + cfg.accel_channels

        # ---- shared patch embedding (applied per-window) -------------------
        self.patch_embed = MultimodalPatchEmbed(
            ppg_channels=cfg.ppg_channels,
            accel_channels=cfg.accel_channels,
            patch_size=cfg.patch_size,
            embed_dim=cfg.embed_dim,
        )

        # ---- state encoder -------------------------------------------------
        self.state_encoder = ViT1D(
            embed_dim=cfg.embed_dim,
            depth=cfg.encoder_depth,
            num_heads=cfg.encoder_heads,
            mlp_ratio=cfg.encoder_mlp_ratio,
            drop=cfg.encoder_drop,
        )
        self.state_proj = StateProjector(cfg.embed_dim, cfg.state_dim)

        # EMA target state encoder (for local + JEPA targets)
        self.target_encoder: ViT1D = copy.deepcopy(self.state_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)
        self.target_proj: StateProjector = copy.deepcopy(self.state_proj)
        for p in self.target_proj.parameters():
            p.requires_grad_(False)

        # ---- action conditioning -------------------------------------------
        self.action_embed: Optional[nn.Embedding] = (
            nn.Embedding(cfg.num_activity_classes, cfg.action_embed_dim)
            if cfg.num_activity_classes > 0
            else None
        )
        action_dim = cfg.action_embed_dim if self.action_embed is not None else 0

        # ---- local dynamics predictor (Gaussian) ---------------------------
        self.local_predictor = LocalDynamicsPredictor(
            state_dim=cfg.state_dim,
            hidden_dim=cfg.local_pred_hidden,
            action_dim=action_dim,
            log_var_min=cfg.log_var_min,
            log_var_max=cfg.log_var_max,
        )

        # ---- global state encoder + predictor (Gaussian) -------------------
        self.global_encoder = GlobalStateEncoder(
            state_dim=cfg.state_dim,
            out_dim=cfg.global_enc_dim,
            depth=cfg.global_enc_depth,
            num_heads=cfg.global_enc_heads,
        )
        self.global_predictor = GlobalDynamicsPredictor(
            global_dim=cfg.global_enc_dim,
            hidden_dim=cfg.global_pred_hidden,
            horizon=cfg.prediction_horizon,
            action_dim=action_dim,
            log_var_min=cfg.log_var_min,
            log_var_max=cfg.log_var_max,
        )

        # ---- intra-window JEPA masker --------------------------------------
        self.masker = TemporalBlockMasker(cfg.masking)

    # ------------------------------------------------------------------
    # EMA update
    # ------------------------------------------------------------------

    @torch.no_grad()
    def update_target_encoder(self, decay: float | None = None) -> None:
        tau = decay if decay is not None else self.cfg.ema_decay
        for p_src, p_tgt in zip(
            list(self.state_encoder.parameters()) + list(self.state_proj.parameters()),
            list(self.target_encoder.parameters()) + list(self.target_proj.parameters()),
        ):
            p_tgt.data.mul_(tau).add_(p_src.data, alpha=1.0 - tau)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _encode_window(self, ppg: Tensor, accel: Tensor) -> tuple[Tensor, Tensor]:
        """
        Encode a single window.

        Returns:
            tokens : (B, 2N, embed_dim)   — per-patch representations
            state  : (B, state_dim)       — pooled latent state vector
        """
        tokens = self.patch_embed(ppg, accel)          # (B, 2N, D)
        reps = self.state_encoder(tokens)               # (B, 2N, D)
        state = self.state_proj(reps.mean(dim=1))       # (B, state_dim)
        return tokens, state

    @torch.no_grad()
    def _target_encode_window(self, ppg: Tensor, accel: Tensor) -> tuple[Tensor, Tensor]:
        tokens = self.patch_embed(ppg, accel)
        reps = self.target_encoder(tokens)
        state = self.target_proj(reps.mean(dim=1))
        return tokens, state

    def _action_emb(self, actions: Optional[Tensor], t: int) -> Optional[Tensor]:
        if self.action_embed is None or actions is None:
            return None
        return self.action_embed(actions[:, t])

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        ppg_seq: Tensor,           # (B, T_seq, ppg_channels, T_win)
        accel_seq: Tensor,         # (B, T_seq, accel_channels, T_win)
        actions: Optional[Tensor] = None,  # (B, T_seq) integer activity labels
    ) -> dict[str, Tensor]:
        """
        Compute all world-model training losses.

        Returns a dict with:
          "loss"         — total weighted loss
          "local_loss"   — local one-step dynamics loss
          "global_loss"  — global multi-step dynamics loss
          "jepa_loss"    — intra-window JEPA masked-patch loss
        """
        cfg = self.cfg
        B, T_seq = ppg_seq.shape[:2]

        # ----------------------------------------------------------------
        # 1. Encode every window into a latent state
        # ----------------------------------------------------------------
        states: list[Tensor] = []
        tgt_states: list[Tensor] = []

        for t in range(T_seq):
            ppg_t = ppg_seq[:, t]        # (B, ppg_channels, T_win)
            accel_t = accel_seq[:, t]    # (B, accel_channels, T_win)
            _, s = self._encode_window(ppg_t, accel_t)
            states.append(s)

        with torch.no_grad():
            for t in range(T_seq):
                ppg_t = ppg_seq[:, t]
                accel_t = accel_seq[:, t]
                _, s_tgt = self._target_encode_window(ppg_t, accel_t)
                tgt_states.append(s_tgt)

        # ----------------------------------------------------------------
        # 2. Local dynamics loss  — Gaussian NLL: predict z_{t+1} from z_t
        # ----------------------------------------------------------------
        local_losses: list[Tensor] = []
        for t in range(T_seq - 1):
            act_emb = self._action_emb(actions, t)
            mu_l, lv_l = self.local_predictor(states[t], act_emb)   # (B, state_dim) each
            z_tgt = F.layer_norm(tgt_states[t + 1], [tgt_states[t + 1].shape[-1]])
            local_losses.append(gaussian_nll(mu_l, lv_l, z_tgt.detach()))
        local_loss = (
            torch.stack(local_losses).mean()
            if local_losses
            else ppg_seq.new_zeros(1).squeeze()
        )

        # ----------------------------------------------------------------
        # 3. Global dynamics loss — Gaussian NLL: predict g_{t+H} from g_t
        # ----------------------------------------------------------------
        global_loss = ppg_seq.new_zeros(1).squeeze()
        H = cfg.history_len
        horizon = cfg.prediction_horizon
        if T_seq >= H + horizon:
            global_losses: list[Tensor] = []
            for t in range(T_seq - H - horizon + 1):
                hist = torch.stack(states[t : t + H], dim=1)         # (B, H, state_dim)
                g_cur = self.global_encoder(hist)                     # (B, global_enc_dim)

                fut = torch.stack(tgt_states[t + H : t + H + horizon], dim=1)
                g_tgt = self.global_encoder(fut.detach())             # (B, global_enc_dim)
                g_tgt = F.layer_norm(g_tgt, [g_tgt.shape[-1]])

                act_emb = self._action_emb(actions, t + H - 1)
                mu_g, lv_g = self.global_predictor(g_cur, act_emb)

                global_losses.append(gaussian_nll(mu_g, lv_g, g_tgt.detach()))
            global_loss = torch.stack(global_losses).mean()

        # ----------------------------------------------------------------
        # 4. Intra-window JEPA loss  (masked-patch prediction, same as V-JEPA2)
        # ----------------------------------------------------------------
        jepa_losses: list[Tensor] = []
        # Apply to the first window to limit compute during joint training
        ppg_0 = ppg_seq[:, 0]
        accel_0 = accel_seq[:, 0]
        tokens_0, _ = self._encode_window(ppg_0, accel_0)
        N = tokens_0.shape[1]

        ctx_ids, tgt_ids = self.masker(B, N, ppg_0.device)
        ctx_tokens = gather_tokens(tokens_0, ctx_ids)
        ctx_reps = self.state_encoder(ctx_tokens)

        with torch.no_grad():
            all_tokens_0 = self.patch_embed(ppg_0, accel_0)
            all_reps_0 = self.target_encoder(all_tokens_0)
        tgt_patch_reps = gather_tokens(all_reps_0, tgt_ids)
        tgt_patch_norm = F.layer_norm(tgt_patch_reps, [tgt_patch_reps.shape[-1]])

        # Simple dot-product matching as lightweight intra-window prediction
        # (full JEPAPredictor can be composed here; omitted to avoid circular import)
        ctx_mean = ctx_reps.mean(dim=1, keepdim=True).expand_as(tgt_patch_norm)
        jepa_loss = F.smooth_l1_loss(ctx_mean, tgt_patch_norm.detach(), beta=cfg.loss_beta)

        # ----------------------------------------------------------------
        # 5. VICReg collapse prevention on batch state vectors
        # ----------------------------------------------------------------
        # Stack all per-window states (B*T_seq, state_dim) for diversity check
        all_states = torch.cat(states, dim=0)          # (B*T_seq, state_dim)
        vc_loss = vicreg_loss(
            all_states,
            var_weight=cfg.vicreg_var_w,
            cov_weight=cfg.vicreg_cov_w,
            gamma=cfg.vicreg_gamma,
        )

        # ----------------------------------------------------------------
        # 6. Combine
        # ----------------------------------------------------------------
        total = (
            cfg.local_loss_weight * local_loss
            + cfg.global_loss_weight * global_loss
            + cfg.jepa_loss_weight * jepa_loss
            + cfg.vicreg_weight * vc_loss
        )

        return {
            "loss": total,
            "local_loss": local_loss,
            "global_loss": global_loss,
            "jepa_loss": jepa_loss,
            "vicreg_loss": vc_loss,
        }

    # ------------------------------------------------------------------
    # Inference helpers
    # ------------------------------------------------------------------

    @torch.no_grad()
    def encode_window(self, ppg: Tensor, accel: Tensor) -> Tensor:
        """
        Encode a single window into a latent state vector.

        Args:
            ppg:   (B, ppg_channels, T)
            accel: (B, accel_channels, T)

        Returns:
            (B, state_dim)
        """
        _, state = self._encode_window(ppg, accel)
        return state

    @torch.no_grad()
    def encode_sequence(self, ppg_seq: Tensor, accel_seq: Tensor) -> Tensor:
        """
        Encode a sequence of windows into a sequence of latent states.

        Args:
            ppg_seq:   (B, T_seq, ppg_channels, T_win)
            accel_seq: (B, T_seq, accel_channels, T_win)

        Returns:
            (B, T_seq, state_dim)
        """
        T_seq = ppg_seq.shape[1]
        states = [
            self.encode_window(ppg_seq[:, t], accel_seq[:, t])
            for t in range(T_seq)
        ]
        return torch.stack(states, dim=1)   # (B, T_seq, state_dim)

    @torch.no_grad()
    def global_state(self, ppg_seq: Tensor, accel_seq: Tensor) -> Tensor:
        """
        Compute the global activity-level state from a window history.

        Args:
            ppg_seq:   (B, H, ppg_channels, T_win)
            accel_seq: (B, H, accel_channels, T_win)

        Returns:
            (B, global_enc_dim)
        """
        state_seq = self.encode_sequence(ppg_seq, accel_seq)   # (B, H, state_dim)
        return self.global_encoder(state_seq)                   # (B, global_enc_dim)

    @torch.no_grad()
    def predict_next(
        self, ppg: Tensor, accel: Tensor, action: Optional[Tensor] = None
    ) -> tuple[Tensor, Tensor]:
        """
        Predict the Gaussian distribution over the next window's latent state.

        The predicted standard deviation σ can serve as an uncertainty signal
        for downstream tasks such as anomaly detection.

        Args:
            ppg:    (B, ppg_channels, T)
            accel:  (B, accel_channels, T)
            action: (B,) optional integer activity label

        Returns:
            mu    : (B, state_dim) predicted mean of next latent state
            sigma : (B, state_dim) predicted standard deviation (not log-variance)
        """
        z = self.encode_window(ppg, accel)
        act_emb = self.action_embed(action) if (self.action_embed and action is not None) else None
        mu, log_var = self.local_predictor(z, act_emb)
        return mu, torch.exp(0.5 * log_var)
