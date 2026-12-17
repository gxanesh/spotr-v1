"""Prototype/Part head for Phase 2 of the R@1 push.

Replaces the global GeM + fusion + descriptor head with K=8 learnable part
prototypes that softly assign patch tokens to parts, pool per-part, project,
and concatenate into a 1024-d descriptor. A view-specific BNNeck (separate
BatchNorm + Linear for drone vs satellite) lifts the Phase 1 LBW
viewpoint-asymmetry from the aggregation level into the descriptor level
so each branch can drift in feature space without breaking the shared
metric (symmetric multi-positive InfoNCE in the loss restores the metric).

Reference: plan §2.1 in ``docs/stage1_r1push_plan.md``.

Input:  fused patch token map ``[B, C, H, W]`` (post-LBW, pre-pool).
Output: ``[B, K * part_dim]`` L2-normalized descriptor (default 8*128 = 1024).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class PrototypePartHead(nn.Module):
    """Part-prototype pooling with view-specific BNNeck."""

    def __init__(
        self,
        feature_dim: int = 768,
        num_parts: int = 8,
        part_dim: int = 128,
        warmstart_path: Optional[str] = None,
        bnneck_no_bias: bool = True,
    ):
        super().__init__()
        if num_parts <= 0:
            raise ValueError(f"num_parts must be > 0, got {num_parts}")
        if part_dim <= 0:
            raise ValueError(f"part_dim must be > 0, got {part_dim}")
        self.feature_dim = feature_dim
        self.num_parts = num_parts
        self.part_dim = part_dim
        self.output_dim = num_parts * part_dim
        self._token_scale = feature_dim ** -0.5  # 1/sqrt(C) for softmax stability

        # Part prototypes — optionally warm-started from K-means centroids
        # produced by ``scripts/precompute_prototype_warmstart.py``.
        self.prototypes = nn.Parameter(torch.empty(num_parts, feature_dim))
        if warmstart_path and Path(warmstart_path).exists():
            arr = np.load(warmstart_path)
            if arr.shape != (num_parts, feature_dim):
                raise ValueError(
                    f"warmstart shape {arr.shape} does not match expected "
                    f"({num_parts}, {feature_dim})"
                )
            self.prototypes.data.copy_(torch.from_numpy(arr).to(dtype=torch.float32))
            self._warmstarted = True
        else:
            nn.init.xavier_normal_(self.prototypes)
            self._warmstarted = False

        # K independent per-part MLPs: feature_dim -> part_dim with a midpoint
        # bottleneck. K=8 is small enough that the Python loop overhead is
        # negligible vs. the tensor ops.
        hidden = feature_dim // 2
        self.part_mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(feature_dim, hidden),
                nn.GELU(),
                nn.Linear(hidden, part_dim),
            )
            for _ in range(num_parts)
        ])

        # View-specific BNNeck (BatchNorm + Linear). Standard ReID trick:
        # the BatchNorm zeros the bias and we leave its bias frozen so the
        # post-BN descriptor centers on zero before the Linear+L2-norm.
        self.bnneck_drone = nn.Sequential(
            nn.BatchNorm1d(self.output_dim),
            nn.Linear(self.output_dim, self.output_dim),
        )
        self.bnneck_satellite = nn.Sequential(
            nn.BatchNorm1d(self.output_dim),
            nn.Linear(self.output_dim, self.output_dim),
        )
        if bnneck_no_bias:
            for m in (self.bnneck_drone[0], self.bnneck_satellite[0]):
                m.bias.requires_grad = False

        # Last-forward assignment cached for diagnostic logging (per plan §2.4:
        # if any part captures > 50% mass, K is too small or warm-start failed).
        self._last_assignment: Optional[torch.Tensor] = None

    def forward(
        self,
        features: torch.Tensor,
        viewpoint: str = 'drone',
    ) -> torch.Tensor:
        """Compute the part-pooled L2-normalized descriptor.

        Args:
            features: ``[B, C, H, W]`` post-LBW spatial feature map.
            viewpoint: ``'drone'`` or ``'satellite'`` — routes through the
                matching BNNeck.

        Returns:
            ``[B, output_dim]`` L2-normalized descriptor.
        """
        if features.dim() != 4 or features.shape[1] != self.feature_dim:
            raise ValueError(
                f"features must be [B, {self.feature_dim}, H, W], got {tuple(features.shape)}"
            )

        B = features.shape[0]
        # [B, N, C] where N = H * W. The .transpose to put C last so einsum
        # treats N as the token axis.
        tokens = features.flatten(2).transpose(1, 2)

        # Soft assignment of each token to parts. Scale by 1/sqrt(C) (same
        # convention as attention) for numerical stability of the softmax.
        logits = torch.einsum('bnc,kc->bnk', tokens, self.prototypes) * self._token_scale
        assignment = F.softmax(logits, dim=-1)  # softmax over K parts

        # Cache for diagnostics (mean mass per part, used by the entropy log).
        self._last_assignment = assignment.detach()

        # Weighted pool: f_k = sum_i A_k[i] * tokens[i]. [B, K, C].
        part_features = torch.einsum('bnk,bnc->bkc', assignment, tokens)

        # Per-part MLP: [B, K, C] -> K concatenated [B, part_dim] outputs.
        per_part_outs = [self.part_mlps[k](part_features[:, k, :]) for k in range(self.num_parts)]
        part_descriptors = torch.cat(per_part_outs, dim=-1)  # [B, K*part_dim]

        # View-specific BNNeck + L2-norm. BatchNorm1d needs B >= 2 in train
        # mode; in eval mode it uses running stats so single-sample passes
        # work fine.
        bnneck = self.bnneck_drone if viewpoint == 'drone' else self.bnneck_satellite
        if self.training and B == 1:
            # Avoid the "Expected more than 1 value per channel when training"
            # error; fall back to eval-mode stats for this one-shot case.
            was_training = bnneck[0].training
            bnneck[0].eval()
            descriptor = bnneck(part_descriptors)
            if was_training:
                bnneck[0].train()
        else:
            descriptor = bnneck(part_descriptors)
        return F.normalize(descriptor, dim=-1)

    @torch.no_grad()
    def part_mass_stats(self) -> Optional[Tuple[float, ...]]:
        """Mean assignment mass per part over the most recent forward pass.

        Returns ``None`` before any forward has been run, otherwise a tuple
        of ``num_parts`` floats summing to 1. Used by the training loop's
        per-epoch diagnostic per plan §2.4.
        """
        if self._last_assignment is None:
            return None
        # _last_assignment: [B, N, K] -> mean over batch and tokens -> [K]
        return tuple(self._last_assignment.mean(dim=(0, 1)).cpu().tolist())
