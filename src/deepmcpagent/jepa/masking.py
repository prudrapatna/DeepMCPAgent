"""
Temporal block masking for JEPA training on physiological time series.

V-JEPA2 uses multi-block masking: a small *context* region (≈15% of patches)
is kept visible to the context encoder, while one or more large contiguous
*target* blocks (≈85% total) must be predicted by the predictor.

Here we adapt this to 1D temporal patch sequences:
  - Context patches are drawn uniformly at random (scattered).
  - Target patches form `num_target_blocks` contiguous temporal blocks whose
    union never overlaps the context patches.

All indices are returned as long tensors so they can be used directly with
torch.gather() in the encoder and predictor.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor


@dataclass
class MaskingConfig:
    # Fraction of the total patches kept as *visible* context
    context_mask_ratio: float = 0.15
    # Number of contiguous temporal blocks that form the prediction target
    num_target_blocks: int = 4
    # Each target block spans approximately this fraction of all patches
    target_block_size_ratio: float = 0.20


class TemporalBlockMasker:
    """
    Generate context and target patch index tensors for a batch of sequences.

    Calling an instance returns two index tensors:
      ctx_ids  (B, num_context)  — indices of context (visible) patches
      tgt_ids  (B, num_target*)  — indices of target patches, zero-padded to the
                                   longest target set in the batch

    The context encoder sees only ctx_ids; the predictor must recover the
    representations of tgt_ids from ctx representations + mask tokens.
    """

    def __init__(self, cfg: MaskingConfig | None = None) -> None:
        self.cfg = cfg or MaskingConfig()

    def __call__(
        self, batch_size: int, num_patches: int, device: torch.device
    ) -> tuple[Tensor, Tensor]:
        cfg = self.cfg
        num_context = max(1, int(num_patches * cfg.context_mask_ratio))
        block_size = max(1, int(num_patches * cfg.target_block_size_ratio))

        ctx_list: list[Tensor] = []
        tgt_list: list[Tensor] = []

        for _ in range(batch_size):
            # --- context: uniformly random scattered patches ---
            perm = torch.randperm(num_patches, device=device)
            ctx_ids = perm[:num_context].sort().values   # (num_context,)

            # --- target: contiguous temporal blocks ---
            ctx_set: set[int] = set(ctx_ids.tolist())
            tgt_set: set[int] = set()
            for _ in range(cfg.num_target_blocks):
                max_start = max(0, num_patches - block_size)
                start = int(torch.randint(0, max_start + 1, (1,)).item())
                tgt_set |= set(range(start, min(num_patches, start + block_size)))

            # Target must not overlap context
            tgt_set -= ctx_set
            if not tgt_set:
                # Fallback: all non-context patches become the target
                tgt_set = set(range(num_patches)) - ctx_set

            tgt_ids = torch.tensor(sorted(tgt_set), dtype=torch.long, device=device)
            ctx_list.append(ctx_ids)
            tgt_list.append(tgt_ids)

        # Stack context (fixed width) and zero-pad target to max width in batch
        ctx_tensor = torch.stack(ctx_list)                              # (B, num_context)
        max_tgt = max(t.shape[0] for t in tgt_list)
        tgt_tensor = torch.zeros(batch_size, max_tgt, dtype=torch.long, device=device)
        for b, t in enumerate(tgt_list):
            tgt_tensor[b, : t.shape[0]] = t

        return ctx_tensor, tgt_tensor


def gather_tokens(tokens: Tensor, ids: Tensor) -> Tensor:
    """
    Select patch tokens at specified positions.

    Args:
        tokens: (B, N, D)
        ids:    (B, K)  integer indices into the N dimension

    Returns:
        (B, K, D)
    """
    D = tokens.shape[2]
    return torch.gather(tokens, 1, ids.unsqueeze(-1).expand(-1, -1, D))
