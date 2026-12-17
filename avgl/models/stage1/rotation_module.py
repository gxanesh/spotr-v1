"""
Rotation-Equivariant Module for AVGL++
Addresses orientation dependency (359% error increase when orientation unknown).
Combines rotation augmentation with explicit orientation regression.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import math


class RotationRegressionHead(nn.Module):
    """
    Predicts relative orientation between query and reference images.
    
    Can operate in two modes:
    1. Discretized bins (360 bins for 1-degree resolution)
    2. Direct regression with sine/cosine outputs
    
    The predicted orientation enables:
    - Pre-alignment before feature matching
    - Canonical pose estimation
    """
    
    def __init__(
        self,
        feature_dim: int = 512,
        hidden_dim: int = 256,
        num_bins: int = 360,
        use_regression: bool = True
    ):
        super().__init__()
        
        self.feature_dim = feature_dim
        self.num_bins = num_bins
        self.use_regression = use_regression
        
        # Feature combination (query ⊙ reference)
        self.feature_combine = nn.Sequential(
            nn.Linear(feature_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1)
        )
        
        if use_regression:
            # Direct regression: predict sin(θ) and cos(θ)
            self.regressor = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Linear(hidden_dim // 2, 2)  # [sin(θ), cos(θ)]
            )
        else:
            # Classification over bins
            self.classifier = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Linear(hidden_dim // 2, num_bins)
            )
        
        # Confidence estimation
        self.confidence_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
    
    def forward(
        self,
        query_features: torch.Tensor,
        reference_features: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict relative orientation.
        
        Args:
            query_features: Query global descriptor [B, C]
            reference_features: Reference global descriptor [B, C]
            
        Returns:
            theta: Predicted relative orientation in radians [B]
            confidence: Prediction confidence [B]
        """
        # Combine features (element-wise product captures correlation)
        combined = torch.cat([
            query_features * reference_features,  # Element-wise product
            query_features - reference_features   # Difference
        ], dim=-1)
        
        hidden = self.feature_combine(combined)
        
        if self.use_regression:
            # Predict sin/cos
            sin_cos = self.regressor(hidden)
            sin_theta, cos_theta = sin_cos[:, 0], sin_cos[:, 1]
            
            # Normalize to unit circle
            norm = torch.sqrt(sin_theta**2 + cos_theta**2 + 1e-8)
            sin_theta = sin_theta / norm
            cos_theta = cos_theta / norm
            
            # Convert to angle
            theta = torch.atan2(sin_theta, cos_theta)
        else:
            # Classification
            logits = self.classifier(hidden)
            probs = F.softmax(logits, dim=-1)
            
            # Soft argmax for differentiable angle
            bin_centers = torch.linspace(0, 2*math.pi, self.num_bins, device=logits.device)
            sin_bins = torch.sin(bin_centers)
            cos_bins = torch.cos(bin_centers)
            
            sin_theta = (probs * sin_bins).sum(dim=-1)
            cos_theta = (probs * cos_bins).sum(dim=-1)
            theta = torch.atan2(sin_theta, cos_theta)
        
        # Confidence
        confidence = self.confidence_head(hidden).squeeze(-1)
        
        return theta, confidence
    
    def predict_with_uncertainty(
        self,
        query_features: torch.Tensor,
        reference_features: torch.Tensor,
        num_samples: int = 10
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict orientation with Monte Carlo dropout uncertainty.
        
        Args:
            query_features: Query features [B, C]
            reference_features: Reference features [B, C]
            num_samples: Number of MC samples
            
        Returns:
            theta_mean: Mean predicted angle [B]
            theta_std: Standard deviation (uncertainty) [B]
        """
        self.train()  # Enable dropout
        
        thetas = []
        for _ in range(num_samples):
            theta, _ = self.forward(query_features, reference_features)
            thetas.append(theta)
        
        self.eval()
        
        # Circular mean and std
        thetas = torch.stack(thetas, dim=0)  # [num_samples, B]
        sin_mean = thetas.sin().mean(dim=0)
        cos_mean = thetas.cos().mean(dim=0)
        theta_mean = torch.atan2(sin_mean, cos_mean)
        
        # Circular standard deviation
        R = torch.sqrt(sin_mean**2 + cos_mean**2)
        theta_std = torch.sqrt(-2 * torch.log(R + 1e-8))
        
        return theta_mean, theta_std


class RotationConsistencyLoss(nn.Module):
    """
    Loss to enforce rotation-invariant descriptor learning.
    
    Key insight: A rotated query should produce the same descriptor
    as the original, ensuring the model is robust to unknown orientations.
    """
    
    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = temperature
    
    def forward(
        self,
        original_desc: torch.Tensor,
        rotated_desc: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute rotation consistency loss.
        
        Args:
            original_desc: Descriptor of original image [B, C]
            rotated_desc: Descriptor of rotated image [B, C]
            
        Returns:
            loss: MSE loss between descriptors
        """
        # L2 normalize
        original_desc = F.normalize(original_desc, dim=-1)
        rotated_desc = F.normalize(rotated_desc, dim=-1)
        
        # Cosine similarity should be 1
        similarity = (original_desc * rotated_desc).sum(dim=-1)
        
        # Loss: 1 - similarity (want to maximize similarity)
        loss = (1 - similarity).mean()
        
        return loss


class RotationAugmentor(nn.Module):
    """
    Rotation augmentation module for training.
    Applies random rotations to images and tracks the rotation angle.
    """
    
    def __init__(self, p: float = 0.5):
        super().__init__()
        self.p = p
    
    def forward(
        self,
        images: torch.Tensor,
        angles: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply random rotation augmentation.
        
        Args:
            images: Input images [B, C, H, W]
            angles: Optional specific rotation angles [B] in radians
            
        Returns:
            rotated: Rotated images [B, C, H, W]
            angles: Applied rotation angles [B]
        """
        B = images.shape[0]
        device = images.device
        
        if angles is None:
            # Random angles
            angles = torch.rand(B, device=device) * 2 * math.pi
            
            # Apply augmentation with probability p
            mask = torch.rand(B, device=device) < self.p
            angles = angles * mask.float()
        
        # Create rotation matrices
        cos_a = torch.cos(angles)
        sin_a = torch.sin(angles)
        
        # Affine transformation matrix [B, 2, 3]
        theta = torch.zeros(B, 2, 3, device=device)
        theta[:, 0, 0] = cos_a
        theta[:, 0, 1] = -sin_a
        theta[:, 1, 0] = sin_a
        theta[:, 1, 1] = cos_a
        
        # Apply rotation using grid_sample
        grid = F.affine_grid(theta, images.shape, align_corners=False)
        rotated = F.grid_sample(images, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
        
        return rotated, angles


class RotationOrientationLoss(nn.Module):
    """
    Loss for orientation regression training.
    Uses both direct angle loss and sin/cos loss for stability.
    """
    
    def __init__(self, weight_angle: float = 1.0, weight_sincos: float = 0.5):
        super().__init__()
        self.weight_angle = weight_angle
        self.weight_sincos = weight_sincos
    
    def forward(
        self,
        pred_theta: torch.Tensor,
        gt_theta: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute orientation prediction loss.
        
        Args:
            pred_theta: Predicted angles [B] in radians
            gt_theta: Ground truth angles [B] in radians
            
        Returns:
            loss: Combined angular loss
        """
        # Circular distance (handles wraparound)
        angle_diff = pred_theta - gt_theta
        angle_diff = torch.atan2(torch.sin(angle_diff), torch.cos(angle_diff))
        angle_loss = angle_diff.abs().mean()
        
        # Sin/cos loss (more stable gradients)
        sin_loss = F.mse_loss(torch.sin(pred_theta), torch.sin(gt_theta))
        cos_loss = F.mse_loss(torch.cos(pred_theta), torch.cos(gt_theta))
        sincos_loss = sin_loss + cos_loss
        
        loss = self.weight_angle * angle_loss + self.weight_sincos * sincos_loss
        
        return loss


def rotate_features(features: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """
    Rotate spatial features by given angle.
    Used for pre-alignment before matching.
    
    Args:
        features: Feature maps [B, C, H, W]
        angle: Rotation angles [B] in radians
        
    Returns:
        rotated: Rotated feature maps [B, C, H, W]
    """
    B = features.shape[0]
    device = features.device
    
    cos_a = torch.cos(-angle)  # Negative for inverse rotation
    sin_a = torch.sin(-angle)
    
    theta = torch.zeros(B, 2, 3, device=device)
    theta[:, 0, 0] = cos_a
    theta[:, 0, 1] = -sin_a
    theta[:, 1, 0] = sin_a
    theta[:, 1, 1] = cos_a
    
    grid = F.affine_grid(theta, features.shape, align_corners=False)
    rotated = F.grid_sample(features, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
    
    return rotated
