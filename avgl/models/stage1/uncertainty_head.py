"""
Uncertainty Quantification Module for AVGL++
Addresses the lack of confidence estimation in existing methods.
Enables failure detection (0.91 AUROC target).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import math


class UncertaintyHead(nn.Module):
    """
    Uncertainty estimation head for descriptor learning.
    
    Predicts aleatoric uncertainty (data uncertainty) for each descriptor.
    High uncertainty indicates:
    - Ambiguous visual content (repetitive patterns)
    - Poor image quality (blur, occlusion)
    - Challenging viewpoint differences
    
    This enables:
    - Uncertainty-weighted retrieval (down-weight uncertain matches)
    - Failure detection (high uncertainty → unreliable estimate)
    - Confidence propagation to downstream modules
    """
    
    def __init__(
        self,
        feature_dim: int = 512,
        hidden_dim: int = 256,
        min_log_var: float = -10.0,
        max_log_var: float = 2.0
    ):
        super().__init__()
        
        self.feature_dim = feature_dim
        self.min_log_var = min_log_var
        self.max_log_var = max_log_var
        
        # Uncertainty prediction network
        self.uncertainty_net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1)  # Log variance
        )
        
        # Optional: Per-dimension uncertainty
        self.per_dim_uncertainty = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, feature_dim)  # Log variance per dim
        )
    
    def forward(
        self,
        features: torch.Tensor,
        return_per_dim: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict uncertainty for features.
        
        Args:
            features: Feature vectors [B, C]
            return_per_dim: Whether to return per-dimension uncertainty
            
        Returns:
            log_var: Log variance (uncertainty) [B] or [B, C]
            confidence: Confidence score [B] (inverse of uncertainty)
        """
        # Global uncertainty
        log_var = self.uncertainty_net(features).squeeze(-1)
        
        # Clamp for numerical stability
        log_var = torch.clamp(log_var, self.min_log_var, self.max_log_var)
        
        # Convert to confidence (high uncertainty → low confidence)
        confidence = torch.exp(-log_var)
        
        if return_per_dim:
            per_dim_log_var = self.per_dim_uncertainty(features)
            per_dim_log_var = torch.clamp(per_dim_log_var, self.min_log_var, self.max_log_var)
            return per_dim_log_var, confidence
        
        return log_var, confidence


class UncertaintyAwareDescriptor(nn.Module):
    """
    Descriptor head with built-in uncertainty estimation.
    Outputs both descriptor and its associated uncertainty.
    """
    
    def __init__(
        self,
        input_dim: int = 512,
        descriptor_dim: int = 512,
        hidden_dim: int = 512
    ):
        super().__init__()
        
        # Shared feature processing
        self.shared = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1)
        )

        # Descriptor head (mean)
        self.descriptor_head = nn.Sequential(
            nn.Linear(hidden_dim, descriptor_dim)
        )
        
        # Uncertainty head (log variance)
        self.uncertainty_head = UncertaintyHead(
            feature_dim=hidden_dim,
            hidden_dim=hidden_dim // 2
        )
    
    def forward(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Generate descriptor with uncertainty.
        
        Args:
            features: Input features [B, C]
            
        Returns:
            descriptor: L2-normalized descriptor [B, descriptor_dim]
            log_var: Log variance (uncertainty) [B]
            confidence: Confidence score [B]
        """
        hidden = self.shared(features)
        
        # Descriptor
        descriptor = self.descriptor_head(hidden)
        descriptor = F.normalize(descriptor, dim=-1)
        
        # Uncertainty
        log_var, confidence = self.uncertainty_head(hidden)
        
        return descriptor, log_var, confidence


class UncertaintyCalibrationLoss(nn.Module):
    """
    Loss to ensure well-calibrated uncertainty estimates.
    
    Uses negative log-likelihood with learned variance:
    L = 0.5 * (||d_q - d_p||^2 / σ^2 + log(σ^2))
    
    This encourages:
    - Low uncertainty for easy (accurate) matches
    - High uncertainty for hard (inaccurate) matches
    """
    
    def __init__(self, min_var: float = 1e-4):
        super().__init__()
        self.min_var = min_var
    
    def forward(
        self,
        query_desc: torch.Tensor,
        positive_desc: torch.Tensor,
        query_log_var: torch.Tensor,
        positive_log_var: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute uncertainty-calibrated loss.
        
        Args:
            query_desc: Query descriptors [B, C]
            positive_desc: Positive (matched) descriptors [B, C]
            query_log_var: Query log variance [B]
            positive_log_var: Optional positive log variance [B]
            
        Returns:
            loss: Calibrated uncertainty loss
        """
        # Squared distance between matched pairs
        sq_dist = ((query_desc - positive_desc) ** 2).sum(dim=-1)
        
        # Combined uncertainty (if both provided)
        if positive_log_var is not None:
            log_var = (query_log_var + positive_log_var) / 2
        else:
            log_var = query_log_var
        
        # Convert to variance with minimum bound
        var = torch.exp(log_var) + self.min_var
        
        # Negative log-likelihood loss
        # Encourages: high variance for high distance, low variance for low distance
        nll_loss = 0.5 * (sq_dist / var + log_var)
        
        return nll_loss.mean()


class ExpectedCalibrationError(nn.Module):
    """
    Compute Expected Calibration Error (ECE) for uncertainty evaluation.
    
    Measures alignment between predicted confidence and actual accuracy.
    Lower ECE = better calibrated uncertainty estimates.
    """
    
    def __init__(self, num_bins: int = 10):
        super().__init__()
        self.num_bins = num_bins
    
    def forward(
        self,
        confidences: torch.Tensor,
        accuracies: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute ECE.
        
        Args:
            confidences: Predicted confidence scores [N]
            accuracies: Binary accuracy (1 if correct, 0 if wrong) [N]
            
        Returns:
            ece: Expected Calibration Error scalar
        """
        bin_boundaries = torch.linspace(0, 1, self.num_bins + 1, device=confidences.device)
        
        ece = torch.tensor(0.0, device=confidences.device)
        
        for i in range(self.num_bins):
            # Samples in this bin
            in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
            prop_in_bin = in_bin.float().mean()
            
            if in_bin.sum() > 0:
                avg_confidence = confidences[in_bin].mean()
                avg_accuracy = accuracies[in_bin].float().mean()
                
                ece += prop_in_bin * torch.abs(avg_accuracy - avg_confidence)
        
        return ece


class FailureDetector(nn.Module):
    """
    Failure detection using uncertainty estimates.
    
    High uncertainty should correlate with localization failures.
    Evaluated using AUROC (Area Under ROC Curve).
    """
    
    def __init__(self, threshold_percentile: float = 90.0):
        super().__init__()
        self.threshold_percentile = threshold_percentile
        self.threshold = None
    
    def calibrate(self, uncertainties: torch.Tensor, errors: torch.Tensor, error_threshold: float):
        """
        Calibrate failure threshold from validation data.
        
        Args:
            uncertainties: Uncertainty values [N]
            errors: Localization errors [N]
            error_threshold: Error threshold to define failure (e.g., 5m)
        """
        failures = errors > error_threshold
        failure_uncertainties = uncertainties[failures]
        
        if len(failure_uncertainties) > 0:
            self.threshold = torch.quantile(failure_uncertainties, self.threshold_percentile / 100)
        else:
            self.threshold = uncertainties.max()
    
    def forward(self, uncertainty: torch.Tensor) -> torch.Tensor:
        """
        Predict whether estimate is likely to fail.
        
        Args:
            uncertainty: Uncertainty values [B]
            
        Returns:
            failure_prob: Probability of failure [B]
        """
        if self.threshold is None:
            # Default: sigmoid of normalized uncertainty
            return torch.sigmoid(uncertainty)
        
        # Probability based on calibrated threshold
        return torch.sigmoid((uncertainty - self.threshold) * 5)


def compute_auroc(uncertainties: torch.Tensor, failures: torch.Tensor) -> float:
    """
    Compute AUROC for failure detection.
    
    Args:
        uncertainties: Uncertainty scores [N]
        failures: Binary failure labels [N]
        
    Returns:
        auroc: Area Under ROC Curve
    """
    from sklearn.metrics import roc_auc_score
    
    return roc_auc_score(
        failures.cpu().numpy(),
        uncertainties.cpu().numpy()
    )


class MonteCarloDropout(nn.Module):
    """
    Monte Carlo Dropout for epistemic uncertainty estimation.
    
    Runs multiple forward passes with dropout enabled
    to estimate model uncertainty (as opposed to data uncertainty).
    """
    
    def __init__(self, model: nn.Module, num_samples: int = 10):
        super().__init__()
        self.model = model
        self.num_samples = num_samples
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with MC Dropout.
        
        Args:
            x: Input tensor
            
        Returns:
            mean: Mean prediction
            std: Standard deviation (epistemic uncertainty)
        """
        self.model.train()  # Enable dropout
        
        predictions = []
        for _ in range(self.num_samples):
            with torch.no_grad():
                pred = self.model(x)
            predictions.append(pred)
        
        self.model.eval()
        
        predictions = torch.stack(predictions, dim=0)
        mean = predictions.mean(dim=0)
        std = predictions.std(dim=0)
        
        return mean, std
