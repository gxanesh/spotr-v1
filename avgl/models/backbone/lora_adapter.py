"""LoRA + Conv Adapter modules for Phase 3 of the R@1 push (plan §3.1).

Two complementary parameter-efficient ways to inject task-specific signal into
the inherited (Phase 1) DINOv2-L backbone without re-training the dense
attention weights:

1. ``LoRALinear`` — drops in for an ``nn.Linear`` and adds a rank-``r`` update
   ``W' = W + (alpha / r) * B @ A`` with ``A`` random and ``B`` zero so the
   pre-trained ``W`` is unchanged at init. We apply it to ``attn.qkv`` and
   ``attn.proj`` in blocks 16-23 of DINOv2-L. Adds 2 * 2 * 8 * 24 * 1024 * 8
   params total for 8 blocks × 2 layers × rank-8.

2. ``ConvAdapter3x3`` — a 3×3 conv with channel reduction
   ``C → C/reduction → C`` plus GELU and a residual skip. Operates on the
   spatial [B, C, H, W] form of the patch tokens. Injects local spatial
   inductive bias into late-block features. Plan applies it post-blocks 12,
   16, 20.

The actual injection into ``DINOv2LBWBackbone`` lives in
``avgl/models/backbone/dinov2.py``; this module just exposes the two building
blocks plus a tokens↔spatial helper.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """LoRA wrapper for an ``nn.Linear`` (plan §3.1).

    Forward:
        ``y = base(x) + dropout(x @ A^T) @ B^T * (alpha / r)``

    At init ``B = 0`` so ``y = base(x)`` and the wrapped layer behaves
    identically to the original — important so the inherited Phase 1
    backbone is unchanged at Phase 3 finetune start.
    """

    def __init__(
        self,
        base_linear: nn.Linear,
        rank: int = 8,
        alpha: Optional[float] = None,
        dropout: float = 0.0,
        freeze_base: bool = True,
    ):
        super().__init__()
        if not isinstance(base_linear, nn.Linear):
            raise TypeError(f"LoRALinear expects nn.Linear, got {type(base_linear)}")
        if rank <= 0:
            raise ValueError(f"rank must be > 0, got {rank}")

        self.base = base_linear
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.rank = rank
        self.alpha = float(alpha if alpha is not None else rank)
        self.scaling = self.alpha / self.rank

        # A: [r, in] Kaiming-init  ;  B: [out, r] zero-init.
        self.lora_A = nn.Parameter(torch.empty(rank, self.in_features))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        if freeze_base:
            for p in self.base.parameters():
                p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [..., in_features]
        base_out = self.base(x)
        # Low-rank path: x @ A^T -> [..., r] -> @ B^T -> [..., out_features]
        h = self.dropout(x)
        lora_out = F.linear(h, self.lora_A)         # [..., r]
        lora_out = F.linear(lora_out, self.lora_B)  # [..., out_features]
        return base_out + lora_out * self.scaling

    def extra_repr(self) -> str:
        return (
            f"in={self.in_features}, out={self.out_features}, "
            f"r={self.rank}, alpha={self.alpha}"
        )

    @property
    def weight(self) -> torch.Tensor:
        """Effective weight (base + low-rank update). Useful for inspection / inference fusion."""
        return self.base.weight + (self.lora_B @ self.lora_A) * self.scaling

    @property
    def bias(self) -> Optional[torch.Tensor]:
        return self.base.bias


class ConvAdapter3x3(nn.Module):
    """3×3 conv adapter with channel reduction + GELU + residual (plan §3.1).

    Architecture::

        x [B, C, H, W]
          ├─► Conv3x3 (C→C/r) → GELU → Conv3x3 (C/r→C) → α * y
          └─► x  +
        out [B, C, H, W]

    ``α`` is a learnable scalar initialized to ``init_alpha`` (default 0) so
    the adapter is a no-op at init. The final 3×3 conv's weight is also
    zero-initialized as a belt-and-suspenders measure (zero α + zero weights
    both guarantee identity output before training).
    """

    def __init__(
        self,
        channels: int,
        reduction: int = 4,
        init_alpha: float = 0.0,
        kernel_size: int = 3,
    ):
        super().__init__()
        if channels % reduction != 0:
            raise ValueError(
                f"channels ({channels}) must be divisible by reduction ({reduction})"
            )
        hidden = channels // reduction
        pad = kernel_size // 2
        self.down = nn.Conv2d(channels, hidden, kernel_size=kernel_size, padding=pad)
        self.act = nn.GELU()
        self.up = nn.Conv2d(hidden, channels, kernel_size=kernel_size, padding=pad)
        # Zero-init the up-projection so initial output is exactly zero.
        nn.init.zeros_(self.up.weight)
        if self.up.bias is not None:
            nn.init.zeros_(self.up.bias)
        # Learnable residual scale, optionally non-zero (e.g. 1.0) — but
        # starting at 0 is the safe default to preserve the inherited backbone.
        self.alpha = nn.Parameter(torch.tensor(float(init_alpha)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4:
            raise ValueError(f"ConvAdapter3x3 expects [B, C, H, W], got {tuple(x.shape)}")
        residual = x
        y = self.up(self.act(self.down(x)))
        return residual + self.alpha * y


def tokens_to_spatial(
    tokens: torch.Tensor,
    embed_dim: int,
    grid_size: int,
    cls_offset: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert a (B, N+cls, D) token tensor to (B, D, H, W).

    Returns ``(spatial, cls_tokens)`` so the caller can re-attach the CLS
    tokens after the spatial-domain operation. ``cls_offset=0`` for backbones
    without a CLS token.
    """
    if tokens.dim() != 3:
        raise ValueError(f"tokens must be [B, N+cls, D], got {tuple(tokens.shape)}")
    B = tokens.shape[0]
    if cls_offset:
        cls_part = tokens[:, :cls_offset, :]
        patch = tokens[:, cls_offset:, :]
    else:
        cls_part = tokens.new_zeros((B, 0, tokens.shape[-1]))
        patch = tokens
    spatial = patch.transpose(1, 2).reshape(B, embed_dim, grid_size, grid_size)
    return spatial, cls_part


def spatial_to_tokens(
    spatial: torch.Tensor,
    cls_tokens: torch.Tensor,
) -> torch.Tensor:
    """Inverse of ``tokens_to_spatial`` — re-flatten and re-attach CLS."""
    B, D, H, W = spatial.shape
    patch = spatial.reshape(B, D, H * W).transpose(1, 2)
    if cls_tokens.shape[1] > 0:
        return torch.cat([cls_tokens, patch], dim=1)
    return patch
