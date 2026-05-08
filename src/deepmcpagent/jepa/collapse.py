"""
Collapse-prevention utilities for JEPA training on physiological time series.

Both V-JEPA2.1 and Le World Model prevent representational collapse via two
complementary mechanisms:

1. Gaussian NLL prediction loss
   The predictor outputs a diagonal Gaussian N(μ, diag(σ²)) over the target
   patch embedding.  Loss = NLL = (z_target - μ)² / (2σ²) + ½ log σ².

   Why this prevents collapse
   ~~~~~~~~~~~~~~~~~~~~~~~~~~
   If the context encoder collapses (all windows → same representation), the
   predictor could trivially set μ = const.  But the NLL variance term ½ log σ²
   forces the model to *commit* to a small σ², which is only achievable by
   making accurate predictions — which requires diverse, informative context
   representations.  Collapse makes accurate predictions impossible, so the
   encoder is pushed away from it.

2. VICReg variance regularisation  (Bardes et al., 2022)
   Applied to the batch of context representations produced by the encoder.
   For each embedding dimension j, enforce std_j ≥ γ (default γ = 1) across
   the batch.  This directly prevents any single dimension from dying (std → 0).
   An optional covariance term decorrelates dimensions, preventing the encoder
   from encoding the same information in multiple channels.

Both terms are implemented here and composed in the model forward() methods.

References
----------
Bardes, A., Ponce, J., LeCun, Y. (2022). VICReg: Variance-Invariance-Covariance
  Regularization for Self-Supervised Learning. ICLR 2022.
Assran, M., et al. (2023/2025). Self-Supervised Learning from Images / Video
  with a Joint-Embedding Predictive Architecture. V-JEPA2.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


# ---------------------------------------------------------------------------
# Gaussian NLL loss
# ---------------------------------------------------------------------------

# Clamp log-variance to a safe range to avoid numerical issues.
_LOG_VAR_MIN = -10.0
_LOG_VAR_MAX = 10.0


def gaussian_nll(
    pred_mean: Tensor,
    pred_log_var: Tensor,
    target: Tensor,
    reduction: str = "mean",
) -> Tensor:
    """
    Diagonal Gaussian negative log-likelihood.

    Loss = ½ · [ (target - μ)² · exp(-log_var) + log_var ]

    The log_var term prevents the model from simply setting σ² → ∞ to make
    the squared term vanish; it must commit to accurate predictions.

    Args:
        pred_mean    : (B, K, D)  predicted Gaussian mean
        pred_log_var : (B, K, D)  predicted log-variance log σ²
        target       : (B, K, D)  target representation (stop-gradient applied
                                  by the caller)
        reduction    : "mean" | "sum" | "none"

    Returns:
        Scalar loss (or unreduced tensor if reduction == "none").
    """
    log_var = pred_log_var.clamp(_LOG_VAR_MIN, _LOG_VAR_MAX)
    sq_err = (target - pred_mean).pow(2)
    # Per-element NLL (up to additive constants)
    loss = 0.5 * (sq_err * torch.exp(-log_var) + log_var)

    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    return loss


# ---------------------------------------------------------------------------
# VICReg variance regularisation
# ---------------------------------------------------------------------------


def vicreg_var_loss(
    z: Tensor,
    gamma: float = 1.0,
    eps: float = 1e-4,
) -> Tensor:
    """
    Variance regularisation term from VICReg.

    Penalises any embedding dimension whose standard deviation across the
    batch falls below γ, preventing individual dimensions from dying.

    Loss = mean_j max(0, γ - std_j(z))

    Args:
        z     : (B, D)  batch of embedding vectors (before or after pooling)
        gamma : target minimum standard deviation per dimension
        eps   : small value added before sqrt for numerical stability

    Returns:
        Scalar variance regularisation loss.
    """
    # std per embedding dimension across the batch, shape (D,)
    std = torch.sqrt(z.var(dim=0) + eps)
    return F.relu(gamma - std).mean()


def vicreg_cov_loss(z: Tensor) -> Tensor:
    """
    Covariance regularisation term from VICReg.

    Penalises non-zero off-diagonal elements of the embedding covariance
    matrix, decorrelating individual dimensions.

    Loss = (1/D) · Σ_{i≠j} [Cov(z)_ij]²

    Args:
        z : (B, D) batch of embedding vectors (mean-centred internally)

    Returns:
        Scalar covariance regularisation loss.
    """
    B, D = z.shape
    z = z - z.mean(dim=0)
    cov = (z.T @ z) / (B - 1)          # (D, D)
    # Off-diagonal squared elements
    off_diag = cov.pow(2)
    off_diag.fill_diagonal_(0.0)
    return off_diag.sum() / D


def vicreg_loss(
    z: Tensor,
    var_weight: float = 25.0,
    cov_weight: float = 1.0,
    gamma: float = 1.0,
) -> Tensor:
    """
    Full VICReg collapse-prevention regulariser (variance + covariance terms).

    The invariance term (JEPA prediction loss) is computed separately and
    added by the model's forward() method.

    Args:
        z          : (B, D) mean-pooled batch representations from the encoder
        var_weight : scalar weight for the variance term
        cov_weight : scalar weight for the covariance term
        gamma      : target minimum std per dimension

    Returns:
        Scalar combined regularisation loss.
    """
    return var_weight * vicreg_var_loss(z, gamma) + cov_weight * vicreg_cov_loss(z)
