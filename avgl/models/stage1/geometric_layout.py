"""
Geometric Layout Extractor (GLE) for AVGL++
Disentangles geometric structure from appearance features.
Inspired by GeoDTR+ but adapted for UAV cross-view matching.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import math


class GeometricLayoutExtractor(nn.Module):
    """
    Geometric Layout Extractor using learnable geometric slots.
    
    The key insight is that geometric patterns (road layouts, building
    arrangements, intersection structures) transfer across domains,
    while texture-specific features (vegetation color, building styles)
    do not.
    
    Uses cross-attention with learnable query slots to extract
    domain-invariant geometric representations.
    """
    
    def __init__(
        self,
        feature_dim: int = 512,
        num_slots: int = 8,
        num_heads: int = 8,
        dropout: float = 0.1,
        slot_dim: Optional[int] = None,
        num_iterations: int = 3
    ):
        super().__init__()
        
        self.feature_dim = feature_dim
        self.num_slots = num_slots
        self.num_heads = num_heads
        self.slot_dim = slot_dim or feature_dim
        self.num_iterations = num_iterations
        
        # Learnable geometric slot queries
        # These slots learn to attend to different geometric patterns:
        # - Slot 1: Road intersections
        # - Slot 2: Building corners
        # - Slot 3: Open spaces
        # - Slot 4-8: Other geometric structures
        self.slot_queries = nn.Parameter(
            torch.randn(1, num_slots, self.slot_dim) * 0.02
        )
        
        # Cross-attention for slot-feature interaction
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=self.slot_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Key/Value projections for features
        self.feature_proj = nn.Sequential(
            nn.Linear(feature_dim, self.slot_dim),
            nn.LayerNorm(self.slot_dim)
        )
        
        # Slot refinement MLP (for iterative refinement)
        self.slot_mlp = nn.Sequential(
            nn.Linear(self.slot_dim, self.slot_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.slot_dim * 4, self.slot_dim),
            nn.Dropout(dropout)
        )
        
        # GRU for iterative slot update (slot attention style)
        self.slot_gru = nn.GRUCell(self.slot_dim, self.slot_dim)
        
        # Layer norms
        self.norm1 = nn.LayerNorm(self.slot_dim)
        self.norm2 = nn.LayerNorm(self.slot_dim)
        
        # Positional encoding for spatial features
        self.pos_encoding = PositionalEncoding2D(feature_dim)
        
        # Output projection
        self.output_proj = nn.Linear(self.slot_dim * num_slots, feature_dim)
    
    def forward(
        self,
        features: torch.Tensor,
        return_attention: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Extract geometric layout features.
        
        Args:
            features: Spatial feature map [B, C, H, W]
            return_attention: Whether to return attention weights
            
        Returns:
            geometric_features: Disentangled geometric features [B, C]
            attention_weights: Optional attention maps [B, num_slots, H*W]
        """
        B, C, H, W = features.shape
        
        # Flatten spatial dimensions and add positional encoding
        pos_enc = self.pos_encoding(features)
        features_with_pos = features + pos_enc
        features_flat = features_with_pos.flatten(2).permute(0, 2, 1)  # [B, H*W, C]
        
        # Project features to slot dimension
        kv = self.feature_proj(features_flat)  # [B, H*W, slot_dim]
        
        # Expand slot queries for batch
        slots = self.slot_queries.expand(B, -1, -1)  # [B, num_slots, slot_dim]
        
        # Iterative slot refinement (slot attention style)
        attn_weights = None
        for _ in range(self.num_iterations):
            # Cross-attention: slots attend to spatial features
            slots_prev = slots
            attended, attn_weights = self.cross_attention(
                query=self.norm1(slots),
                key=kv,
                value=kv,
                need_weights=return_attention
            )
            
            # GRU update
            slots = self.slot_gru(
                attended.reshape(B * self.num_slots, self.slot_dim),
                slots_prev.reshape(B * self.num_slots, self.slot_dim)
            ).reshape(B, self.num_slots, self.slot_dim)
            
            # MLP refinement with residual
            slots = slots + self.slot_mlp(self.norm2(slots))
        
        # Flatten slots to single vector
        geometric_features = slots.flatten(1)  # [B, num_slots * slot_dim]
        
        # Project to output dimension
        geometric_features = self.output_proj(geometric_features)  # [B, feature_dim]
        
        if return_attention and attn_weights is not None:
            # Reshape attention for visualization [B, num_heads, num_slots, H*W] -> [B, num_slots, H, W]
            attn_weights = attn_weights.mean(dim=1) if attn_weights.dim() == 4 else attn_weights
            attn_weights = attn_weights.view(B, self.num_slots, H, W)
            return geometric_features, attn_weights
        
        return geometric_features, None


class PositionalEncoding2D(nn.Module):
    """
    2D sinusoidal positional encoding for spatial features.
    
    Generates C-dimensional positional encoding matching the feature dimension.
    """
    
    def __init__(self, feature_dim: int, temperature: float = 10000.0):
        super().__init__()
        
        self.feature_dim = feature_dim
        self.temperature = temperature
        
        # Ensure feature_dim is divisible by 4 for x/y sin/cos
        assert feature_dim % 4 == 0, f"feature_dim must be divisible by 4, got {feature_dim}"
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Generate positional encoding.
        
        Args:
            x: Input tensor [B, C, H, W]
            
        Returns:
            pos_enc: Positional encoding [B, C, H, W]
        """
        B, C, H, W = x.shape
        device = x.device
        dtype = x.dtype
        
        # Each of sin_x, cos_x, sin_y, cos_y gets C//4 dimensions
        dim_per_component = C // 4
        
        # Create coordinate grids normalized to [0, 1]
        y_pos = torch.linspace(0, 1, H, device=device, dtype=dtype)
        x_pos = torch.linspace(0, 1, W, device=device, dtype=dtype)
        y_grid, x_grid = torch.meshgrid(y_pos, x_pos, indexing='ij')  # [H, W]
        
        # Compute frequency bands
        dim_t = torch.arange(dim_per_component, device=device, dtype=dtype)
        dim_t = self.temperature ** (2 * (dim_t // 2) / dim_per_component)  # [dim_per_component]
        
        # Compute positional encodings
        # x_grid: [H, W] -> [H, W, 1] / [dim_per_component] -> [H, W, dim_per_component]
        pos_x = x_grid.unsqueeze(-1) * math.pi / dim_t  # Scale by pi for full period
        pos_y = y_grid.unsqueeze(-1) * math.pi / dim_t
        
        # Apply sin and cos
        sin_x = torch.sin(pos_x)  # [H, W, dim_per_component]
        cos_x = torch.cos(pos_x)
        sin_y = torch.sin(pos_y)
        cos_y = torch.cos(pos_y)
        
        # Concatenate all components: [H, W, C]
        pos_enc = torch.cat([sin_y, cos_y, sin_x, cos_x], dim=-1)
        
        # Reshape to [1, C, H, W] and expand for batch
        pos_enc = pos_enc.permute(2, 0, 1).unsqueeze(0)  # [1, C, H, W]
        pos_enc = pos_enc.expand(B, -1, -1, -1)
        
        return pos_enc


class GeometricConsistencyLoss(nn.Module):
    """
    Loss to encourage geometric consistency between
    matched query-reference pairs.
    """
    
    def __init__(self, margin: float = 0.5):
        super().__init__()
        self.margin = margin
    
    def forward(
        self,
        geo_query: torch.Tensor,
        geo_positive: torch.Tensor,
        geo_negative: torch.Tensor
    ) -> torch.Tensor:
        """
        Triplet loss on geometric features.
        
        Args:
            geo_query: Query geometric features [B, C]
            geo_positive: Positive (matched) geometric features [B, C]
            geo_negative: Negative (unmatched) geometric features [B, C]
            
        Returns:
            loss: Triplet margin loss
        """
        # Normalize features
        geo_query = F.normalize(geo_query, dim=-1)
        geo_positive = F.normalize(geo_positive, dim=-1)
        geo_negative = F.normalize(geo_negative, dim=-1)
        
        pos_dist = F.pairwise_distance(geo_query, geo_positive)
        neg_dist = F.pairwise_distance(geo_query, geo_negative)
        
        loss = F.relu(pos_dist - neg_dist + self.margin).mean()
        
        return loss


class SlotAttention(nn.Module):
    """
    Pure Slot Attention module (as in the original paper).
    
    Alternative to cross-attention based GLE.
    Uses competitive attention where slots compete for features.
    """
    
    def __init__(
        self,
        num_slots: int = 8,
        dim: int = 512,
        hidden_dim: int = 512,
        num_iterations: int = 3,
        epsilon: float = 1e-8
    ):
        super().__init__()
        
        self.num_slots = num_slots
        self.dim = dim
        self.num_iterations = num_iterations
        self.epsilon = epsilon
        
        # Slot initialization
        self.slots_mu = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.slots_log_sigma = nn.Parameter(torch.zeros(1, 1, dim))
        
        # Projections
        self.project_q = nn.Linear(dim, dim, bias=False)
        self.project_k = nn.Linear(dim, dim, bias=False)
        self.project_v = nn.Linear(dim, dim, bias=False)
        
        # GRU for slot updates
        self.gru = nn.GRUCell(dim, dim)
        
        # MLP for slot refinement
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim)
        )
        
        # Layer norms
        self.norm_input = nn.LayerNorm(dim)
        self.norm_slots = nn.LayerNorm(dim)
        self.norm_mlp = nn.LayerNorm(dim)
        
        # Scale for attention
        self.scale = dim ** -0.5
    
    def forward(self, inputs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply slot attention.
        
        Args:
            inputs: Input features [B, N, D] where N is number of spatial positions
            
        Returns:
            slots: Slot representations [B, num_slots, D]
            attn: Attention weights [B, num_slots, N]
        """
        B, N, D = inputs.shape
        
        # Initialize slots with learned Gaussian
        mu = self.slots_mu.expand(B, self.num_slots, -1)
        sigma = self.slots_log_sigma.exp().expand(B, self.num_slots, -1)
        slots = mu + sigma * torch.randn_like(mu)
        
        # Normalize inputs
        inputs = self.norm_input(inputs)
        
        # Compute key and value once
        k = self.project_k(inputs)  # [B, N, D]
        v = self.project_v(inputs)  # [B, N, D]
        
        # Iterative refinement
        for _ in range(self.num_iterations):
            slots_prev = slots
            slots = self.norm_slots(slots)
            
            # Compute queries from slots
            q = self.project_q(slots)  # [B, num_slots, D]
            
            # Attention: slots compete for inputs (softmax over slots)
            attn_logits = torch.bmm(q, k.transpose(1, 2)) * self.scale  # [B, num_slots, N]
            attn = F.softmax(attn_logits, dim=1)  # Softmax over SLOTS (competition)
            
            # Weighted mean of values
            attn_normalized = attn / (attn.sum(dim=-1, keepdim=True) + self.epsilon)
            updates = torch.bmm(attn_normalized, v)  # [B, num_slots, D]
            
            # GRU update
            slots = self.gru(
                updates.reshape(B * self.num_slots, D),
                slots_prev.reshape(B * self.num_slots, D)
            ).reshape(B, self.num_slots, D)
            
            # MLP with residual
            slots = slots + self.mlp(self.norm_mlp(slots))
        
        return slots, attn