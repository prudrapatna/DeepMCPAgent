"""
deepmcpagent.jepa — JEPA-based self-supervised learning for physiological time series.

Adapts V-JEPA2 (Assran et al., 2025) and LeCun's latent world model architecture
to multimodal 1D signals: PPG (photoplethysmography) and 3-axis accelerometer data.

Public API
----------
Models
  VJEPA2TimeSeries    V-JEPA2 self-supervised model for single-window PPG/accel data
  VJEPA2Config        Configuration dataclass for VJEPA2TimeSeries

  LeWorldModel        Hierarchical JEPA world model for sequential physiological data
  WorldModelConfig    Configuration dataclass for LeWorldModel

Building blocks
  MultimodalPatchEmbed   1D patch embedding for PPG + accelerometer
  ViT1D                  1D Vision Transformer backbone
  TemporalBlockMasker    Temporal block masking (context + target indices)
  MaskingConfig          Masking hyperparameters

Data
  PPGAccelDataset        Single-window dataset from raw numpy arrays
  PPGAccelSeqDataset     Sequential-window dataset for world-model training
  sliding_windows        Extract overlapping windows from a signal array
  normalize_ppg          Z-score normalise PPG channels
  normalize_accel        Z-score normalise accelerometer axes

Training
  JEPATrainer            Training loop with EMA, cosine-LR, AMP, checkpointing
  TrainerConfig          Trainer configuration dataclass
"""

from .backbone import ViT1D
from .dataset import (
    PPGAccelDataset,
    PPGAccelSeqDataset,
    normalize_accel,
    normalize_ppg,
    sliding_windows,
)
from .embedding import MultimodalPatchEmbed
from .masking import MaskingConfig, TemporalBlockMasker, gather_tokens
from .train import JEPATrainer, TrainerConfig
from .vjepa2_timeseries import VJEPA2Config, VJEPA2TimeSeries
from .world_model import LeWorldModel, WorldModelConfig

__all__ = [
    # Models
    "VJEPA2TimeSeries",
    "VJEPA2Config",
    "LeWorldModel",
    "WorldModelConfig",
    # Building blocks
    "MultimodalPatchEmbed",
    "ViT1D",
    "TemporalBlockMasker",
    "MaskingConfig",
    "gather_tokens",
    # Data
    "PPGAccelDataset",
    "PPGAccelSeqDataset",
    "sliding_windows",
    "normalize_ppg",
    "normalize_accel",
    # Training
    "JEPATrainer",
    "TrainerConfig",
]
