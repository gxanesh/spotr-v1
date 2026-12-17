"""
Feature Pyramid Network for AVGL++
Multi-scale feature extraction for altitude-aware localization.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional


class FeaturePyramidNetwork(nn.Module):
    """
    Feature Pyramid Network for multi-scale feature fusion.
    
    Creates a feature pyramid from backbone outputs, enabling
    altitude-aware feature selection for UAV localization.
    """
    
    def __init__(
        self,
        in_channels_list: List[int],
        out_channels: int = 256,
        extra_blocks: bool = False
    ):
        super().__init__()
        
        self.in_channels_list = in_channels_list
        self.out_channels = out_channels
        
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
                nn.ReLU(inplace=True)
            )
            for _ in in_channels_list
        ])
        
        # Extra top-down blocks for higher-level features
        if extra_blocks:
            self.extra_blocks = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(out_channels, out_channels, 3, stride=2, padding=1),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True)
                )
                for _ in range(2)
            ])
        else:
            self.extra_blocks = None
        
        self.num_levels = len(in_channels_list)
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, inputs: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        Forward pass with top-down pathway.
        
        Args:
            inputs: List of feature maps from backbone [C2, C3, C4, C5]
            
        Returns:
            outputs: List of FPN feature maps [P2, P3, P4, P5]
        """
        assert len(inputs) == self.num_levels
        
        # Lateral connections
        laterals = [
            lateral_conv(x) 
            for lateral_conv, x in zip(self.lateral_convs, inputs)
        ]
        
        # Top-down pathway with lateral connections
        for i in range(self.num_levels - 2, -1, -1):
            laterals[i] = laterals[i] + F.interpolate(
                laterals[i + 1],
                size=laterals[i].shape[-2:],
                mode='bilinear',
                align_corners=False
            )
        
        # Output convolutions
        outputs = [
            output_conv(lateral)
            for output_conv, lateral in zip(self.output_convs, laterals)
        ]
        
        # Extra blocks for higher-level features
        if self.extra_blocks is not None:
            last_feat = outputs[-1]
            for extra_block in self.extra_blocks:
                last_feat = extra_block(last_feat)
                outputs.append(last_feat)
        
        return outputs


class BiFPN(nn.Module):
    """
    Bi-directional Feature Pyramid Network.
    
    Adds bottom-up pathway for better feature fusion.
    More effective than standard FPN for cross-view matching.
    """
    
    def __init__(
        self,
        in_channels_list: List[int],
        out_channels: int = 256,
        num_layers: int = 2
    ):
        super().__init__()
        
        self.num_levels = len(in_channels_list)
        self.out_channels = out_channels
        
        # Initial lateral convolutions
        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(in_ch, out_channels, 1)
            for in_ch in in_channels_list
        ])
        
        # BiFPN layers
        self.bifpn_layers = nn.ModuleList([
            BiFPNLayer(out_channels, self.num_levels)
            for _ in range(num_layers)
        ])
    
    def forward(self, inputs: List[torch.Tensor]) -> List[torch.Tensor]:
        """Forward pass through BiFPN."""
        # Lateral connections
        features = [
            lateral_conv(x)
            for lateral_conv, x in zip(self.lateral_convs, inputs)
        ]
        
        # BiFPN layers
        for bifpn_layer in self.bifpn_layers:
            features = bifpn_layer(features)
        
        return features


class BiFPNLayer(nn.Module):
    """Single BiFPN layer with top-down and bottom-up pathways."""
    
    def __init__(self, channels: int, num_levels: int):
        super().__init__()
        
        self.num_levels = num_levels
        
        # Top-down pathway
        self.td_convs = nn.ModuleList([
            DepthwiseSeparableConv(channels, channels)
            for _ in range(num_levels - 1)
        ])
        
        # Bottom-up pathway
        self.bu_convs = nn.ModuleList([
            DepthwiseSeparableConv(channels, channels)
            for _ in range(num_levels - 1)
        ])
        
        # Learnable weights for feature fusion
        self.td_weights = nn.ParameterList([
            nn.Parameter(torch.ones(2))
            for _ in range(num_levels - 1)
        ])
        
        self.bu_weights = nn.ParameterList([
            nn.Parameter(torch.ones(3 if i > 0 else 2))
            for i in range(num_levels - 1)
        ])
    
    def forward(self, features: List[torch.Tensor]) -> List[torch.Tensor]:
        """Forward pass with bidirectional fusion."""
        # Top-down pathway
        td_features = [features[-1]]
        
        for i in range(self.num_levels - 2, -1, -1):
            # Weighted fusion
            w = F.relu(self.td_weights[self.num_levels - 2 - i])
            w = w / (w.sum() + 1e-4)
            
            upsampled = F.interpolate(
                td_features[0], size=features[i].shape[-2:],
                mode='bilinear', align_corners=False
            )
            
            fused = w[0] * features[i] + w[1] * upsampled
            fused = self.td_convs[self.num_levels - 2 - i](fused)
            
            td_features.insert(0, fused)
        
        # Bottom-up pathway
        bu_features = [td_features[0]]
        
        for i in range(1, self.num_levels):
            w = F.relu(self.bu_weights[i - 1])
            w = w / (w.sum() + 1e-4)
            
            downsampled = F.interpolate(
                bu_features[-1], size=td_features[i].shape[-2:],
                mode='bilinear', align_corners=False
            )
            
            if i < self.num_levels - 1:
                fused = w[0] * features[i] + w[1] * td_features[i] + w[2] * downsampled
            else:
                fused = w[0] * td_features[i] + w[1] * downsampled
            
            fused = self.bu_convs[i - 1](fused)
            bu_features.append(fused)
        
        return bu_features


class DepthwiseSeparableConv(nn.Module):
    """Depthwise separable convolution for efficient computation."""
    
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()
        
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size,
            padding=kernel_size // 2, groups=in_channels, bias=False
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.act(x)
        return x


class AltitudeAwarePooling(nn.Module):
    """
    Altitude-aware multi-scale feature pooling.
    
    Adaptively weights pyramid levels based on UAV altitude.
    Lower altitude → higher resolution features
    Higher altitude → lower resolution features
    """
    
    def __init__(
        self,
        num_levels: int = 4,
        feature_dim: int = 256,
        altitude_range: tuple = (50, 500)  # meters
    ):
        super().__init__()
        
        self.num_levels = num_levels
        self.altitude_range = altitude_range
        
        # Altitude embedding
        self.altitude_embed = nn.Sequential(
            nn.Linear(1, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_levels)
        )
        
        # Feature fusion for uniform weighting
        self.fusion = nn.Sequential(
            nn.Conv2d(feature_dim * num_levels, feature_dim, 1),
            nn.BatchNorm2d(feature_dim),
            nn.ReLU(inplace=True)
        )
    
    def forward(
        self,
        pyramid: List[torch.Tensor],
        altitude: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Altitude-aware feature fusion.
        
        Args:
            pyramid: Multi-scale feature pyramid
            altitude: UAV altitude in meters [B, 1]
            
        Returns:
            Fused feature map
        """
        # Upsample all levels to highest resolution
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
            # Normalize altitude to [0, 1]
            alt_norm = (altitude - self.altitude_range[0]) / (
                self.altitude_range[1] - self.altitude_range[0]
            )
            alt_norm = alt_norm.clamp(0, 1)
            
            # Compute altitude-dependent weights
            weights = torch.softmax(self.altitude_embed(alt_norm), dim=-1)
            weights = weights.view(-1, self.num_levels, 1, 1, 1)
            
            # Weighted sum
            stacked = torch.stack(upsampled, dim=1)
            fused = (stacked * weights).sum(dim=1)
        else:
            # Uniform weighting via concatenation and fusion
            fused = self.fusion(torch.cat(upsampled, dim=1))
        
        return fused
