"""
Training utilities for VJEPA2TimeSeries and LeWorldModel.

Provides a shared Trainer that handles:
  • Cosine-annealed learning rate with linear warm-up
  • AdamW optimiser with weight-decay filtering (no decay on LayerNorm / biases)
  • Gradient clipping
  • EMA target-encoder updates (scheduled decay ramp-up)
  • Basic checkpoint save / resume
  • Optional mixed-precision training (torch.amp)

Usage — V-JEPA2
---------------
    from deepmcpagent.jepa.vjepa2_timeseries import VJEPA2TimeSeries, VJEPA2Config
    from deepmcpagent.jepa.dataset import PPGAccelDataset
    from deepmcpagent.jepa.train import JEPATrainer, TrainerConfig

    cfg   = VJEPA2Config()
    model = VJEPA2TimeSeries(cfg)
    ds    = PPGAccelDataset(ppg_array, accel_array, window_size=cfg.window_size)
    trainer = JEPATrainer(model, ds, TrainerConfig())
    trainer.train()

Usage — Le World Model
----------------------
    from deepmcpagent.jepa.world_model import LeWorldModel, WorldModelConfig
    from deepmcpagent.jepa.dataset import PPGAccelSeqDataset
    from deepmcpagent.jepa.train import JEPATrainer, TrainerConfig

    cfg   = WorldModelConfig()
    model = LeWorldModel(cfg)
    ds    = PPGAccelSeqDataset(ppg_array, accel_array, seq_len=cfg.history_len + cfg.prediction_horizon)
    trainer = JEPATrainer(model, ds, TrainerConfig(world_model=True))
    trainer.train()
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Protocol, Union

import torch
import torch.nn as nn
from torch import Tensor
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset, random_split


# ---------------------------------------------------------------------------
# Protocol: any model whose forward returns a dict with a "loss" key
# ---------------------------------------------------------------------------


class JEPAModel(Protocol):
    def forward(self, *args: Any, **kwargs: Any) -> dict[str, Tensor]: ...
    def update_target_encoder(self, decay: float) -> None: ...
    def parameters(self) -> Any: ...
    def named_parameters(self) -> Any: ...
    def train(self, mode: bool = True) -> Any: ...
    def eval(self) -> Any: ...
    def state_dict(self) -> Any: ...
    def load_state_dict(self, state: Any) -> Any: ...


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class TrainerConfig:
    # DataLoader
    batch_size: int = 64
    num_workers: int = 4
    val_split: float = 0.05        # fraction of data used for validation

    # Optimiser
    lr: float = 1.5e-4
    weight_decay: float = 0.05
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0

    # Schedule
    epochs: int = 100
    warmup_epochs: int = 10

    # EMA decay schedule: linearly ramp from ema_start to ema_end over training
    ema_start: float = 0.996
    ema_end: float = 1.0

    # Checkpoint
    checkpoint_dir: str = "checkpoints"
    save_every_epochs: int = 10
    resume_from: Optional[str] = None

    # Mixed precision
    use_amp: bool = True

    # Logging interval (steps)
    log_every: int = 50

    # Whether the model's forward expects (ppg_seq, accel_seq) rather than
    # per-window (ppg, accel).  Set True for LeWorldModel.
    world_model: bool = False

    # Device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# LR schedule: linear warm-up + cosine decay
# ---------------------------------------------------------------------------


def cosine_warmup_schedule(
    optimizer: AdamW,
    warmup_epochs: int,
    total_epochs: int,
) -> LambdaLR:
    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        progress = (epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return LambdaLR(optimizer, lr_lambda)


# ---------------------------------------------------------------------------
# Optimiser: no weight decay for LN / biases
# ---------------------------------------------------------------------------


def build_optimizer(model: nn.Module, cfg: TrainerConfig) -> AdamW:
    decay_params: list[Tensor] = []
    no_decay_params: list[Tensor] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or name.endswith(".bias"):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    return AdamW(
        [
            {"params": decay_params, "weight_decay": cfg.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=cfg.lr,
        betas=cfg.betas,
    )


# ---------------------------------------------------------------------------
# EMA decay schedule
# ---------------------------------------------------------------------------


def ema_decay_at_epoch(epoch: int, total_epochs: int, cfg: TrainerConfig) -> float:
    """Linearly ramp EMA decay from ema_start → ema_end over training."""
    progress = min(1.0, epoch / max(1, total_epochs))
    return cfg.ema_start + (cfg.ema_end - cfg.ema_start) * progress


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


class JEPATrainer:
    """
    Self-contained training loop for VJEPA2TimeSeries or LeWorldModel.

    Handles optimiser construction, LR scheduling, EMA updates, mixed-precision
    training, checkpointing, and basic train/val logging.
    """

    def __init__(
        self,
        model: nn.Module,
        dataset: Dataset,  # type: ignore[type-arg]
        cfg: TrainerConfig,
    ) -> None:
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.model = model.to(self.device)

        # Train / validation split
        n_val = max(1, int(len(dataset) * cfg.val_split))  # type: ignore[arg-type]
        n_train = len(dataset) - n_val  # type: ignore[arg-type]
        train_ds, val_ds = random_split(dataset, [n_train, n_val])

        self.train_loader = DataLoader(
            train_ds,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=cfg.num_workers,
            pin_memory=True,
            drop_last=True,
        )
        self.val_loader = DataLoader(
            val_ds,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=True,
        )

        self.optimizer = build_optimizer(self.model, cfg)
        self.scheduler = cosine_warmup_schedule(self.optimizer, cfg.warmup_epochs, cfg.epochs)
        self.scaler = torch.amp.GradScaler(enabled=cfg.use_amp)  # type: ignore[attr-defined]

        self.start_epoch = 0
        if cfg.resume_from:
            self._load_checkpoint(cfg.resume_from)

        Path(cfg.checkpoint_dir).mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Forward pass (dispatches to JEPA or World Model)
    # ------------------------------------------------------------------

    def _forward(self, batch: tuple[Tensor, ...]) -> dict[str, Tensor]:
        if self.cfg.world_model:
            # batch = (ppg_seq, accel_seq) or (ppg_seq, accel_seq, labels)
            ppg_seq = batch[0].to(self.device)
            accel_seq = batch[1].to(self.device)
            actions = batch[2].to(self.device) if len(batch) == 3 else None
            return self.model(ppg_seq, accel_seq, actions)  # type: ignore[call-arg]
        else:
            # batch = (ppg, accel) or (ppg, accel, labels)
            ppg = batch[0].to(self.device)
            accel = batch[1].to(self.device)
            return self.model(ppg, accel)  # type: ignore[call-arg]

    # ------------------------------------------------------------------
    # One epoch
    # ------------------------------------------------------------------

    def _run_epoch(self, loader: DataLoader, train: bool = True) -> dict[str, float]:  # type: ignore[type-arg]
        self.model.train(train)
        totals: dict[str, float] = {}
        count = 0

        with torch.set_grad_enabled(train):
            for step, batch in enumerate(loader):
                with torch.amp.autocast(  # type: ignore[attr-defined]
                    device_type=self.device.type, enabled=self.cfg.use_amp
                ):
                    out = self._forward(batch)
                    loss = out["loss"]

                if train:
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad(set_to_none=True)

                for k, v in out.items():
                    totals[k] = totals.get(k, 0.0) + float(v)
                count += 1

                if train and (step + 1) % self.cfg.log_every == 0:
                    avg_loss = totals.get("loss", 0.0) / count
                    lr = self.optimizer.param_groups[0]["lr"]
                    print(f"  step {step+1:5d}  loss={avg_loss:.4f}  lr={lr:.2e}")

        return {k: v / max(1, count) for k, v in totals.items()}

    # ------------------------------------------------------------------
    # Main training loop
    # ------------------------------------------------------------------

    def train(self) -> None:
        cfg = self.cfg
        for epoch in range(self.start_epoch, cfg.epochs):
            decay = ema_decay_at_epoch(epoch, cfg.epochs, cfg)

            # --- train ---
            train_metrics = self._run_epoch(self.train_loader, train=True)

            # EMA update after each epoch (one update per step is also valid;
            # here we do it once for simplicity — override _run_epoch if needed)
            if hasattr(self.model, "update_target_encoder"):
                self.model.update_target_encoder(decay)  # type: ignore[union-attr]

            self.scheduler.step()

            # --- validate ---
            val_metrics = self._run_epoch(self.val_loader, train=False)

            self._log_epoch(epoch, train_metrics, val_metrics, decay)

            if (epoch + 1) % cfg.save_every_epochs == 0 or epoch == cfg.epochs - 1:
                self._save_checkpoint(epoch)

    # ------------------------------------------------------------------
    # Checkpoint helpers
    # ------------------------------------------------------------------

    def _save_checkpoint(self, epoch: int) -> None:
        path = Path(self.cfg.checkpoint_dir) / f"epoch_{epoch + 1:04d}.pt"
        torch.save(
            {
                "epoch": epoch + 1,
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "scaler": self.scaler.state_dict(),
            },
            path,
        )
        print(f"Checkpoint saved → {path}")

    def _load_checkpoint(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.scheduler.load_state_dict(ckpt["scheduler"])
        self.scaler.load_state_dict(ckpt["scaler"])
        self.start_epoch = ckpt["epoch"]
        print(f"Resumed from {path} (epoch {self.start_epoch})")

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    @staticmethod
    def _log_epoch(
        epoch: int,
        train: dict[str, float],
        val: dict[str, float],
        ema_decay: float,
    ) -> None:
        train_str = "  ".join(f"train_{k}={v:.4f}" for k, v in train.items())
        val_str = "  ".join(f"val_{k}={v:.4f}" for k, v in val.items())
        print(f"[epoch {epoch + 1:4d}]  {train_str}  {val_str}  ema={ema_decay:.5f}")
