"""
Dataset utilities for PPG and accelerometer time series.

Provides:
  PPGAccelDataset      — a general-purpose windowed dataset accepting numpy arrays.
  PPGAccelSeqDataset   — sequences of consecutive windows for the world model.
  normalize_ppg        — band-pass-like z-score normalisation for PPG signals.
  normalize_accel      — per-axis z-score normalisation for accelerometer data.
  sliding_windows      — extract overlapping windows from a 1-D or 2-D array.

Expected data layout
--------------------
Both datasets accept NumPy arrays of shape:
  ppg   : (N_samples, ppg_channels)  or  (N_samples,)  for single-channel
  accel : (N_samples, 3)  — three axes

They slice the data into fixed-length windows and convert them to tensors
of shape  (ppg_channels, window_size)  /  (accel_channels, window_size).

Compatible public datasets
--------------------------
  • PPG-DaLiA        https://archive.ics.uci.edu/dataset/495
  • MIMIC-III waveform  (Physionet)
  • IEEE SPC 2015    (Physionet)
  • WESAD            https://archive.ics.uci.edu/dataset/465
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# Signal preprocessing
# ---------------------------------------------------------------------------


def normalize_ppg(ppg: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Z-score normalise each PPG channel independently.

    Args:
        ppg : (..., N_samples)  or  (N_samples,)
        eps : small constant for numerical stability

    Returns:
        Normalised array with the same shape.
    """
    mean = ppg.mean(axis=-1, keepdims=True)
    std = ppg.std(axis=-1, keepdims=True)
    return (ppg - mean) / (std + eps)


def normalize_accel(accel: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Z-score normalise each accelerometer axis independently.

    Args:
        accel : (..., N_samples) or (N_samples,) — broadcast over leading dims
        eps   : small constant for numerical stability

    Returns:
        Normalised array with the same shape.
    """
    mean = accel.mean(axis=-1, keepdims=True)
    std = accel.std(axis=-1, keepdims=True)
    return (accel - mean) / (std + eps)


def sliding_windows(
    signal: np.ndarray,
    window_size: int,
    stride: int,
) -> np.ndarray:
    """
    Extract overlapping windows from a multi-channel signal.

    Args:
        signal      : (N_samples, C) or (N_samples,) — raw signal
        window_size : number of samples per window
        stride      : step between consecutive windows

    Returns:
        (num_windows, C, window_size) or (num_windows, window_size) if C == 1
    """
    if signal.ndim == 1:
        signal = signal[:, np.newaxis]
    N, C = signal.shape
    num_windows = max(0, (N - window_size) // stride + 1)
    idx = np.arange(window_size)[np.newaxis, :] + stride * np.arange(num_windows)[:, np.newaxis]
    windows = signal[idx]                     # (num_windows, window_size, C)
    return windows.transpose(0, 2, 1)         # (num_windows, C, window_size)


# ---------------------------------------------------------------------------
# Single-window dataset
# ---------------------------------------------------------------------------


class PPGAccelDataset(Dataset[tuple[Tensor, Tensor]]):
    """
    Dataset of fixed-length PPG + accelerometer windows.

    Each item is a tuple (ppg, accel) where:
      ppg   : (ppg_channels, window_size)  float32 tensor
      accel : (accel_channels, window_size) float32 tensor

    Args:
        ppg         : Raw PPG array (N_samples, ppg_channels) or (N_samples,).
        accel       : Raw accelerometer array (N_samples, accel_channels).
        window_size : Number of samples per window.
        stride      : Step between consecutive windows.  stride == window_size
                      gives non-overlapping windows; stride < window_size gives
                      overlapping windows (data augmentation).
        normalize   : If True, apply z-score normalisation per channel per window.
        labels      : Optional (N_samples,) integer label array for activity
                      recognition.  When provided, __getitem__ returns a third
                      tensor: the majority label within the window.
    """

    def __init__(
        self,
        ppg: np.ndarray,
        accel: np.ndarray,
        window_size: int = 500,
        stride: int = 250,
        normalize: bool = True,
        labels: Optional[np.ndarray] = None,
    ) -> None:
        if ppg.ndim == 1:
            ppg = ppg[:, np.newaxis]
        if accel.ndim == 1:
            accel = accel[:, np.newaxis]

        assert ppg.shape[0] == accel.shape[0], (
            f"PPG and accelerometer must have the same number of samples. "
            f"Got {ppg.shape[0]} and {accel.shape[0]}."
        )

        self.ppg_wins = sliding_windows(ppg, window_size, stride)     # (W, C_ppg, T)
        self.accel_wins = sliding_windows(accel, window_size, stride)  # (W, C_acc, T)
        self.normalize = normalize
        self.labels: Optional[np.ndarray] = None

        if labels is not None:
            assert labels.shape[0] == ppg.shape[0]
            label_wins = sliding_windows(labels[:, np.newaxis], window_size, stride)
            # Majority vote per window
            self.labels = np.array(
                [np.bincount(w.flatten().astype(int)).argmax() for w in label_wins]
            )

    def __len__(self) -> int:
        return self.ppg_wins.shape[0]

    def __getitem__(self, idx: int) -> tuple[Tensor, ...]:
        ppg = self.ppg_wins[idx].astype(np.float32)     # (C_ppg, T)
        accel = self.accel_wins[idx].astype(np.float32) # (C_acc, T)

        if self.normalize:
            ppg = normalize_ppg(ppg).astype(np.float32)
            accel = normalize_accel(accel).astype(np.float32)

        ppg_t = torch.from_numpy(ppg)
        accel_t = torch.from_numpy(accel)

        if self.labels is not None:
            return ppg_t, accel_t, torch.tensor(int(self.labels[idx]), dtype=torch.long)
        return ppg_t, accel_t


# ---------------------------------------------------------------------------
# Sequential-window dataset (for world model training)
# ---------------------------------------------------------------------------


class PPGAccelSeqDataset(Dataset[tuple[Tensor, Tensor]]):
    """
    Dataset of *sequences* of consecutive windows for world-model training.

    Each item is a tuple (ppg_seq, accel_seq) where:
      ppg_seq   : (seq_len, ppg_channels, window_size)
      accel_seq : (seq_len, accel_channels, window_size)

    This layout is the direct input to LeWorldModel.forward().

    Args:
        ppg         : Raw PPG array (N_samples, ppg_channels) or (N_samples,).
        accel       : Raw accelerometer array (N_samples, accel_channels).
        window_size : Samples per window.
        stride      : Step between consecutive windows within a sequence.
        seq_len     : Number of consecutive windows per training sample.
        seq_stride  : Step between the start of consecutive training sequences.
        normalize   : If True, apply per-channel z-score normalisation.
        labels      : Optional (N_samples,) integer labels; returned as (seq_len,)
                      tensor of per-window majority labels.
    """

    def __init__(
        self,
        ppg: np.ndarray,
        accel: np.ndarray,
        window_size: int = 500,
        stride: int = 500,
        seq_len: int = 8,
        seq_stride: int = 1,
        normalize: bool = True,
        labels: Optional[np.ndarray] = None,
    ) -> None:
        # First build the full per-window dataset
        self._base = PPGAccelDataset(
            ppg, accel, window_size=window_size, stride=stride,
            normalize=normalize, labels=labels,
        )
        self.seq_len = seq_len
        self.seq_stride = seq_stride
        self.has_labels = labels is not None

        # Number of valid starting points for sequences
        self._n_seq = max(0, (len(self._base) - seq_len) // seq_stride + 1)

    def __len__(self) -> int:
        return self._n_seq

    def __getitem__(self, idx: int) -> tuple[Tensor, ...]:
        start = idx * self.seq_stride
        ppg_frames: list[Tensor] = []
        accel_frames: list[Tensor] = []
        label_frames: list[Tensor] = []

        for t in range(self.seq_len):
            item = self._base[start + t]
            ppg_frames.append(item[0])
            accel_frames.append(item[1])
            if self.has_labels:
                label_frames.append(item[2])  # type: ignore[index]

        ppg_seq = torch.stack(ppg_frames)    # (seq_len, C_ppg, T)
        accel_seq = torch.stack(accel_frames) # (seq_len, C_acc, T)

        if self.has_labels:
            return ppg_seq, accel_seq, torch.stack(label_frames)
        return ppg_seq, accel_seq


# ---------------------------------------------------------------------------
# Collate helpers
# ---------------------------------------------------------------------------


def collate_world_model(
    batch: list[tuple[Tensor, ...]],
) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, Tensor]:
    """
    Collate a batch from PPGAccelSeqDataset for DataLoader use.

    Stacks along dim 0 → (B, seq_len, C, T).
    """
    ppg = torch.stack([item[0] for item in batch])
    accel = torch.stack([item[1] for item in batch])
    if len(batch[0]) == 3:
        labels = torch.stack([item[2] for item in batch])  # type: ignore[index]
        return ppg, accel, labels
    return ppg, accel
