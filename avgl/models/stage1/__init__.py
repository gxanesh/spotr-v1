"""
AVGL++ Stage 1: Coarse Localization

Components:
- CoarseLocalizer: Main Stage 1 model
- GeometricLayoutExtractor: Domain-invariant geometric feature extraction
- DomainAdversarialModule: Cross-area generalization via GRL
- RotationRegressionHead: Orientation estimation
- UncertaintyAwareDescriptor: Confidence estimation

Usage:
    from avgl.models.stage1 import CoarseLocalizer, build_coarse_localizer
    
    # Build from config
    model = build_coarse_localizer(cfg)
    
    # Or manually
    model = CoarseLocalizer(
        backbone='efficientvit_b1',
        descriptor_dim=512,
        num_geometric_slots=8,
        enable_domain_adversarial=True,
        enable_rotation=True,
        enable_uncertainty=True
    )
"""

from .coarse_localizer import CoarseLocalizer, build_coarse_localizer
from .geometric_layout import (
    GeometricLayoutExtractor,
    PositionalEncoding2D,
    GeometricConsistencyLoss
)
from .domain_adversarial import (
    DomainAdversarialModule,
    DomainAdversarialLoss,
    GradientReversalLayer,
    DomainClassifier,
    DomainBalancedSampler
)
from .rotation_module import (
    RotationRegressionHead,
    RotationAugmentor,
    RotationConsistencyLoss,
    RotationOrientationLoss,
    rotate_features
)
from .uncertainty_head import (
    UncertaintyHead,
    UncertaintyAwareDescriptor,
    UncertaintyCalibrationLoss,
    ExpectedCalibrationError,
    FailureDetector,
    MonteCarloDropout,
    compute_auroc
)

__all__ = [
    # Main model
    'CoarseLocalizer',
    'build_coarse_localizer',
    
    # Geometric Layout
    'GeometricLayoutExtractor',
    'PositionalEncoding2D',
    'GeometricConsistencyLoss',
    
    # Domain Adversarial
    'DomainAdversarialModule',
    'DomainAdversarialLoss',
    'GradientReversalLayer',
    'DomainClassifier',
    'DomainBalancedSampler',
    
    # Rotation
    'RotationRegressionHead',
    'RotationAugmentor',
    'RotationConsistencyLoss',
    'RotationOrientationLoss',
    'rotate_features',
    
    # Uncertainty
    'UncertaintyHead',
    'UncertaintyAwareDescriptor',
    'UncertaintyCalibrationLoss',
    'ExpectedCalibrationError',
    'FailureDetector',
    'MonteCarloDropout',
    'compute_auroc',
]
