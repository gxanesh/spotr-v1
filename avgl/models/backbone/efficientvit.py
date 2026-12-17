"""
EfficientViT Backbone for AVGL++
Lightweight Vision Transformer with Cascaded Group Attention
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional
import timm


class EfficientViTBackbone(nn.Module):
    """
    EfficientViT-B1 backbone for efficient feature extraction.
    
    Key advantages over standard ViT:
    - Cascaded Group Attention (CGA) for linear complexity
    - Multi-scale feature extraction via FPN-style output
    - 9.1M parameters vs 86M for ViT-Base
    - ~8ms inference on GPU
    """
    
    def __init__(
        self,
        model_name: str = 'efficientvit_b1',
        pretrained: bool = True,
        output_stride: int = 16,
        out_channels: int = 512,
        freeze_stages: int = 0
    ):
        super().__init__()
        
        self.model_name = model_name
        self.out_channels = out_channels
        
        # Load pretrained EfficientViT
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(0, 1, 2, 3)  # Multi-scale outputs
        )
        
        # Get feature dimensions from backbone
        self.feature_dims = self.backbone.feature_info.channels()
        
        # Feature Pyramid Network for multi-scale fusion
        self.fpn = FeaturePyramidNetwork(
            in_channels_list=self.feature_dims,
            out_channels=out_channels
        )
        
        # Final projection
        self.proj = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.GELU()
        )
        
        # Freeze early stages if specified
        if freeze_stages > 0:
            self._freeze_stages(freeze_stages)
    
    def _freeze_stages(self, num_stages: int):
        """Freeze early stages for fine-tuning."""
        for i, (name, param) in enumerate(self.backbone.named_parameters()):
            if i < num_stages * 50:  # Approximate params per stage
                param.requires_grad = False
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Forward pass.
        
        Args:
            x: Input tensor [B, 3, H, W]
            
        Returns:
            features: Main feature map [B, C, H/16, W/16]
            pyramid: Multi-scale feature pyramid for altitude adaptation
        """
        # Extract multi-scale features
        pyramid = self.backbone(x)
        
        # FPN fusion
        fpn_features = self.fpn(pyramid)
        
        # Main output (highest resolution after FPN)
        features = self.proj(fpn_features[-1])
        
        return features, fpn_features
    
    def get_output_dim(self) -> int:
        """Return output feature dimension."""
        return self.out_channels


class FeaturePyramidNetwork(nn.Module):
    """
    Feature Pyramid Network for multi-scale feature fusion.
    Enables altitude-aware feature selection.
    """
    
    def __init__(
        self,
        in_channels_list: List[int],
        out_channels: int = 256
    ):
        super().__init__()
        
        # Lateral connections (1x1 conv to unify channels)
        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(in_ch, out_channels, 1)
            for in_ch in in_channels_list
        ])
        
        # Output convolutions (3x3 conv to smooth features)
        self.output_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(out_channels, out_channels, 3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.GELU()
            )
            for _ in in_channels_list
        ])
        
        self.num_levels = len(in_channels_list)
    
    def forward(self, inputs: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        Forward pass with top-down pathway.
        
        Args:
            inputs: List of feature maps from backbone [P2, P3, P4, P5]
            
        Returns:
            outputs: List of refined feature maps
        """
        # Lateral connections
        laterals = [conv(x) for conv, x in zip(self.lateral_convs, inputs)]
        
        # Top-down pathway
        for i in range(self.num_levels - 2, -1, -1):
            laterals[i] = laterals[i] + F.interpolate(
                laterals[i + 1],
                size=laterals[i].shape[-2:],
                mode='bilinear',
                align_corners=False
            )
        
        # Output convolutions
        outputs = [conv(lat) for conv, lat in zip(self.output_convs, laterals)]
        
        return outputs


class AltitudeAwarePooling(nn.Module):
    """
    Altitude-aware multi-scale feature pooling.
    Adaptively weights pyramid levels based on UAV altitude.
    """
    
    def __init__(
        self,
        num_levels: int = 4,
        feature_dim: int = 512
    ):
        super().__init__()
        
        self.num_levels = num_levels
        
        # Altitude embedding
        self.altitude_embed = nn.Sequential(
            nn.Linear(1, 64),
            nn.ReLU(),
            nn.Linear(64, num_levels)
        )
        
        # Level fusion
        self.fusion = nn.Sequential(
            nn.Conv2d(feature_dim * num_levels, feature_dim, 1),
            nn.BatchNorm2d(feature_dim),
            nn.GELU()
        )
    
    def forward(
        self,
        pyramid: List[torch.Tensor],
        altitude: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass with altitude-aware weighting.
        
        Args:
            pyramid: Multi-scale feature pyramid
            altitude: UAV altitude in meters [B, 1] (optional)
            
        Returns:
            fused: Fused feature map
        """
        # Upsample all levels to same resolution
        target_size = pyramid[0].shape[-2:]
        upsampled = []
        
        for feat in pyramid:
            if feat.shape[-2:] != target_size:
                feat = F.interpolate(
                    feat, size=target_size,
                    mode='bilinear', align_corners=False
                )
            upsampled.append(feat)
        
        if altitude is not None:
            # Compute altitude-dependent weights
            weights = torch.softmax(self.altitude_embed(altitude), dim=-1)
            weights = weights.view(-1, self.num_levels, 1, 1, 1)
            
            # Weighted sum
            stacked = torch.stack(upsampled, dim=1)
            fused = (stacked * weights).sum(dim=1)
        else:
            # Uniform weighting (concatenate and fuse)
            fused = self.fusion(torch.cat(upsampled, dim=1))
        
        return fused


def build_backbone(cfg) -> EfficientViTBackbone:
    """Build backbone from config."""
    return EfficientViTBackbone(
        model_name=cfg.model.backbone,
        pretrained=cfg.model.pretrained,
        out_channels=cfg.model.stage1.descriptor_dim
    )
