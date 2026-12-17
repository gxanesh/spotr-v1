"""
AVGL++ (SPOT-R paper release, DINOv2-L full-FT subset)

This is a trimmed vendored subset of the AVGL++ codebase, containing only the
Stage-1 model, datasets, and the SPOT-R evaluator needed to reproduce the
DINOv2-L full-fine-tune + SPOT-R results reported in the paper. The full
pipeline (Stage-2/Stage-3, other backbones, training) is intentionally omitted.
"""

from .models.stage1.coarse_localizer import CoarseLocalizer

__version__ = "0.1.0"
__all__ = ["CoarseLocalizer"]
