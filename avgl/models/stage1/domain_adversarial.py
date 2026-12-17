"""
Domain Adversarial Training Module for AVGL++
Addresses the cross-area generalization gap (34% R@1 drop).
Uses Gradient Reversal Layer (GRL) for domain-invariant feature learning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
from typing import Optional, Tuple


class GradientReversalFunction(Function):
    """
    Gradient Reversal Layer (GRL) for domain adversarial training.
    
    During forward pass: identity function
    During backward pass: negates gradients and scales by lambda
    
    This forces the feature extractor to produce features that
    cannot be distinguished by the domain classifier, thus learning
    domain-invariant representations.
    """
    
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambda_: float) -> torch.Tensor:
        ctx.lambda_ = lambda_
        return x.clone()
    
    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None]:
        # Negate and scale gradients
        return -ctx.lambda_ * grad_output, None


class GradientReversalLayer(nn.Module):
    """
    Gradient Reversal Layer wrapper module.
    
    Lambda scheduling: Start with lambda=0, gradually increase to target
    to allow initial feature learning before imposing domain confusion.
    """
    
    def __init__(self, lambda_: float = 1.0):
        super().__init__()
        self.lambda_ = lambda_
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return GradientReversalFunction.apply(x, self.lambda_)
    
    def set_lambda(self, lambda_: float):
        """Update lambda value during training."""
        self.lambda_ = lambda_


class DomainClassifier(nn.Module):
    """
    Domain classifier for adversarial training.
    
    Tries to predict which dataset/domain a feature came from.
    The GRL ensures the feature extractor learns to confuse this classifier.
    """
    
    def __init__(
        self,
        feature_dim: int = 512,
        hidden_dim: int = 256,
        num_domains: int = 4,  # CVUSA, VIGOR, University-1652, CVACT
        dropout: float = 0.3
    ):
        super().__init__()
        
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_domains)
        )
    
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Predict domain from features.
        
        Args:
            features: Feature vector [B, feature_dim]
            
        Returns:
            logits: Domain classification logits [B, num_domains]
        """
        return self.classifier(features)


class DomainAdversarialModule(nn.Module):
    """
    Complete Domain Adversarial Training module.
    
    Combines GRL with domain classifier for learning domain-invariant features.
    Supports lambda scheduling for stable training.
    """
    
    def __init__(
        self,
        feature_dim: int = 512,
        num_domains: int = 4,
        hidden_dim: int = 256,
        lambda_init: float = 0.0,
        lambda_target: float = 0.1,
        lambda_schedule_epochs: int = 20,
        use_spatial_features: bool = True
    ):
        super().__init__()
        
        self.feature_dim = feature_dim
        self.num_domains = num_domains
        self.lambda_target = lambda_target
        self.lambda_schedule_epochs = lambda_schedule_epochs
        self.use_spatial_features = use_spatial_features
        
        # Gradient Reversal Layer
        self.grl = GradientReversalLayer(lambda_init)
        
        # Domain classifier
        self.domain_classifier = DomainClassifier(
            feature_dim=feature_dim,
            hidden_dim=hidden_dim,
            num_domains=num_domains
        )
        
        # Optional: Spatial domain classifier (for feature maps)
        if use_spatial_features:
            self.spatial_classifier = nn.Sequential(
                nn.Conv2d(feature_dim, hidden_dim, 3, padding=1),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(hidden_dim, num_domains)
            )
        
        # Track current epoch for lambda scheduling
        self.current_epoch = 0
    
    def update_lambda(self, epoch: int):
        """
        Update lambda based on training epoch.
        
        Uses sigmoid schedule for smooth transition:
        lambda = lambda_target * (2 / (1 + exp(-10 * p)) - 1)
        where p = epoch / lambda_schedule_epochs
        """
        self.current_epoch = epoch
        
        if epoch >= self.lambda_schedule_epochs:
            lambda_val = self.lambda_target
        else:
            p = epoch / self.lambda_schedule_epochs
            lambda_val = self.lambda_target * (2 / (1 + torch.exp(torch.tensor(-10 * p)).item()) - 1)
        
        self.grl.set_lambda(lambda_val)
        
        return lambda_val
    
    def forward(
        self,
        features: torch.Tensor,
        spatial_features: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass with gradient reversal.
        
        Args:
            features: Global feature vector [B, feature_dim]
            spatial_features: Optional spatial feature map [B, C, H, W]
            
        Returns:
            domain_logits: Domain prediction logits [B, num_domains]
            spatial_logits: Optional spatial domain logits [B, num_domains]
        """
        # Apply GRL and classify
        reversed_features = self.grl(features)
        domain_logits = self.domain_classifier(reversed_features)
        
        spatial_logits = None
        if self.use_spatial_features and spatial_features is not None:
            reversed_spatial = self.grl(spatial_features)
            spatial_logits = self.spatial_classifier(reversed_spatial)
        
        return domain_logits, spatial_logits


class DomainAdversarialLoss(nn.Module):
    """
    Domain adversarial loss for training.
    
    The loss encourages domain confusion - the domain classifier
    should have uniform predictions across all domains.
    """
    
    def __init__(
        self,
        num_domains: int = 4,
        label_smoothing: float = 0.1
    ):
        super().__init__()
        
        self.num_domains = num_domains
        self.ce_loss = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    
    def forward(
        self,
        domain_logits: torch.Tensor,
        domain_labels: torch.Tensor,
        spatial_logits: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute domain adversarial loss.
        
        Args:
            domain_logits: Predicted domain logits [B, num_domains]
            domain_labels: Ground truth domain labels [B]
            spatial_logits: Optional spatial domain logits [B, num_domains]
            
        Returns:
            loss: Domain classification loss (to be maximized via GRL)
        """
        loss = self.ce_loss(domain_logits, domain_labels)
        
        if spatial_logits is not None:
            loss = loss + 0.5 * self.ce_loss(spatial_logits, domain_labels)
        
        return loss


class DomainBalancedSampler:
    """
    Sampler that ensures balanced domain representation in each batch.
    Critical for effective domain adversarial training.
    """
    
    def __init__(
        self,
        domain_labels: torch.Tensor,
        batch_size: int,
        num_domains: int
    ):
        self.domain_labels = domain_labels
        self.batch_size = batch_size
        self.num_domains = num_domains
        
        # Create indices for each domain
        self.domain_indices = {}
        for d in range(num_domains):
            self.domain_indices[d] = (domain_labels == d).nonzero(as_tuple=True)[0]
        
        # Samples per domain per batch
        self.samples_per_domain = batch_size // num_domains
    
    def __iter__(self):
        """Generate balanced batches."""
        # Shuffle indices within each domain
        shuffled = {
            d: indices[torch.randperm(len(indices))]
            for d, indices in self.domain_indices.items()
        }
        
        # Generate batches
        max_batches = min(
            len(indices) // self.samples_per_domain
            for indices in shuffled.values()
        )
        
        for i in range(max_batches):
            batch = []
            for d in range(self.num_domains):
                start = i * self.samples_per_domain
                end = start + self.samples_per_domain
                batch.extend(shuffled[d][start:end].tolist())
            
            yield batch
    
    def __len__(self):
        return min(
            len(indices) // self.samples_per_domain
            for indices in self.domain_indices.values()
        )
