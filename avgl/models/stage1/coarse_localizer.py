"""
Stage 1: Coarse Localizer for AVGL++
Combines all Stage 1 components for domain-invariant, rotation-robust retrieval.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional, List

from .geometric_layout import GeometricLayoutExtractor
from .domain_adversarial import DomainAdversarialModule
from .rotation_module import RotationRegressionHead, RotationAugmentor
from .uncertainty_head import UncertaintyAwareDescriptor
from .prototype_head import PrototypePartHead
from ..backbone.efficientvit import EfficientViTBackbone, AltitudeAwarePooling
from ..backbone.dinov2 import DINOv2Backbone, DINOv2LBWBackbone


class GeM(nn.Module):
    """Generalized Mean Pooling — emphasizes discriminative regions over uniform averaging."""

    def __init__(self, p: float = 3.0, eps: float = 1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self.p.clamp(min=1.0, max=10.0)
        return F.adaptive_avg_pool2d(x.clamp(min=self.eps).pow(p), 1).pow(1.0 / p)


class GroupGeM(nn.Module):
    """
    Group Generalized Mean Pooling.

    Splits channels into G groups, each with its own learnable p parameter.
    Allows different feature groups to have different pooling behaviors:
    some can be more max-like (large p), others more average-like (small p).
    Particularly suited for ViT backbones where different transformer heads
    capture different types of patterns.

    Reference: "Group Generalized Mean Pooling for Vision Transformer", 2023
    """

    def __init__(self, num_features: int, num_groups: int = 16, p: float = 3.0, eps: float = 1e-6):
        super().__init__()
        assert num_features % num_groups == 0, \
            f"num_features ({num_features}) must be divisible by num_groups ({num_groups})"
        self.num_features = num_features
        self.num_groups = num_groups
        self.group_size = num_features // num_groups
        # One learnable p per group
        self.p = nn.Parameter(torch.ones(num_groups) * p)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, C, H, W]
        Returns:
            [B, C, 1, 1]
        """
        B, C, H, W = x.shape
        # Clamp p per group to safe range
        p = self.p.clamp(min=1.0, max=10.0)  # [G]

        # Reshape to expose groups: [B, G, group_size, H, W]
        x_grouped = x.view(B, self.num_groups, self.group_size, H, W)

        # Apply per-group power: broadcast p [G] -> [1, G, 1, 1, 1]
        p_view = p.view(1, self.num_groups, 1, 1, 1)
        x_pow = x_grouped.clamp(min=self.eps).pow(p_view)

        # Average pool per group across spatial dims
        x_pooled = x_pow.mean(dim=(3, 4), keepdim=False)  # [B, G, group_size]

        # Apply inverse power per group
        p_inv = (1.0 / p).view(1, self.num_groups, 1)
        x_pooled = x_pooled.pow(p_inv)

        # Reshape back to [B, C, 1, 1]
        out = x_pooled.view(B, C, 1, 1)
        return out


class CoarseLocalizer(nn.Module):
    """
    Stage 1: Domain-Invariant Coarse Localization
    
    Key components:
    1. EfficientViT-B1 backbone for efficient feature extraction
    2. Geometric Layout Extractor (GLE) for domain-invariant features
    3. Domain Adversarial Training (GRL) for cross-area generalization
    4. Rotation Regression Head for orientation estimation
    5. Uncertainty Head for confidence estimation
    
    Input: Query image, Reference database
    Output: Top-K candidates with confidence scores and relative orientation
    """
    
    def __init__(
        self,
        backbone: str = 'efficientvit_b1',
        descriptor_dim: int = 512,
        num_geometric_slots: int = 8,
        num_domains: int = 4,
        enable_domain_adversarial: bool = True,
        enable_rotation: bool = True,
        enable_uncertainty: bool = True,
        enable_altitude_aware: bool = True,
        enable_geometric_layout: bool = True,
        pretrained: bool = True,
        freeze_backbone_stages: int = 0,
        pooling: str = 'gem',          # 'gap' | 'gem' | 'group_gem'
        gem_p: float = 3.0,
        ggem_groups: int = 16,
        img_size: int = 0,             # 0 = auto-detect from backbone (DINOv2: 392)
        use_lbw: bool = False,         # Learnable Block Weighting
        lbw_viewpoint_specific: bool = True,
        lbw_init_mode: str = 'uniform',  # 'uniform' or 'cka_guided'
        lbw_fusion_type: str = 'static',  # 'static' (LBW) or 'attention' (Exp E)
        lbw_fusion_mode: str = 'learned',  # 'learned' | 'frozen_uniform' | 'final_block'
        lbw_attn_dim: int = 128,
        # Phase 2 prototype/part head (plan §2.1)
        enable_prototype_head: bool = False,
        prototype_num_parts: int = 8,
        prototype_part_dim: int = 128,
        prototype_warmstart_path: Optional[str] = None,
        # Phase 3: Conv-LoRA + Conv adapters on the backbone (plan §3.1)
        enable_lora: bool = False,
        lora_rank: int = 8,
        lora_alpha: Optional[float] = None,
        lora_dropout: float = 0.0,
        lora_blocks: Optional[Tuple[int, ...]] = None,
        enable_conv_adapter: bool = False,
        conv_adapter_blocks: Tuple[int, ...] = (12, 16, 20),
        conv_adapter_reduction: int = 4,
        drop_path_rate: float = 0.0,
    ):
        super().__init__()

        self.descriptor_dim = descriptor_dim
        self.enable_domain_adversarial = enable_domain_adversarial
        self.enable_rotation = enable_rotation
        self.use_lbw = use_lbw
        self.enable_uncertainty = enable_uncertainty
        self.enable_altitude_aware = enable_altitude_aware
        self.enable_geometric_layout = enable_geometric_layout
        self.enable_prototype_head = enable_prototype_head
        
        # === Backbone ===
        if use_lbw and ('dinov2' in backbone or backbone.startswith('vit_')):
            self.backbone = DINOv2LBWBackbone(
                model_name=backbone,
                pretrained=pretrained,
                out_channels=descriptor_dim,
                freeze_stages=freeze_backbone_stages,
                img_size=img_size,
                lbw_viewpoint_specific=lbw_viewpoint_specific,
                lbw_init_mode=lbw_init_mode,
                lbw_fusion_type=lbw_fusion_type,
                lbw_fusion_mode=lbw_fusion_mode,
                lbw_attn_dim=lbw_attn_dim,
                enable_lora=enable_lora,
                lora_rank=lora_rank,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                lora_blocks=lora_blocks,
                enable_conv_adapter=enable_conv_adapter,
                conv_adapter_blocks=conv_adapter_blocks,
                conv_adapter_reduction=conv_adapter_reduction,
                enable_pyramid=enable_altitude_aware,
                drop_path_rate=drop_path_rate,
            )
        elif 'dinov2' in backbone or backbone.startswith('vit_'):
            self.backbone = DINOv2Backbone(
                model_name=backbone,
                pretrained=pretrained,
                out_channels=descriptor_dim,
                freeze_stages=freeze_backbone_stages,
                img_size=img_size,
                drop_path_rate=drop_path_rate,
            )
        else:
            self.backbone = EfficientViTBackbone(
                model_name=backbone,
                pretrained=pretrained,
                out_channels=descriptor_dim,
                freeze_stages=freeze_backbone_stages
            )
        
        # === Geometric Layout Extractor ===
        if enable_geometric_layout:
            self.gle = GeometricLayoutExtractor(
                feature_dim=descriptor_dim,
                num_slots=num_geometric_slots,
                num_heads=8,
                num_iterations=3
            )
        else:
            self.gle = None
        
        # === Pooling (configurable) ===
        if pooling == 'group_gem':
            self.gap = GroupGeM(num_features=descriptor_dim, num_groups=ggem_groups, p=gem_p)
        elif pooling == 'gem':
            self.gap = GeM(p=gem_p)
        else:  # 'gap'
            self.gap = nn.AdaptiveAvgPool2d(1)
        
        # === Feature Fusion (GAP + GLE if enabled, else GAP only) ===
        fusion_in_dim = descriptor_dim * 2 if enable_geometric_layout else descriptor_dim
        self.fusion = nn.Sequential(
            nn.Linear(fusion_in_dim, descriptor_dim),
            nn.LayerNorm(descriptor_dim),
            nn.GELU(),
            nn.Dropout(0.1)
        )
        
        # === Descriptor Head with Uncertainty ===
        if enable_uncertainty:
            self.descriptor_head = UncertaintyAwareDescriptor(
                input_dim=descriptor_dim,
                descriptor_dim=descriptor_dim
            )
        else:
            self.descriptor_head = nn.Sequential(
                nn.Linear(descriptor_dim, descriptor_dim),
                nn.Dropout(0.2),  # ← ADD dropout for regularization
                nn.LayerNorm(descriptor_dim)
            )

        # === Phase 2 Prototype/Part Head + Combiner ===
        # When enabled, the part head consumes the post-LBW spatial feature
        # map [B, descriptor_dim, H, W] and emits a 1024-d part descriptor;
        # the combiner concatenates the global (descriptor_head output) with
        # the part descriptor and projects back to 1024-d. The combined
        # descriptor becomes the primary retrieval output; the global and
        # part descriptors are kept as auxiliary signals for the Phase 2
        # loss bundle.
        if enable_prototype_head:
            self.prototype_head = PrototypePartHead(
                feature_dim=descriptor_dim,
                num_parts=prototype_num_parts,
                part_dim=prototype_part_dim,
                warmstart_path=prototype_warmstart_path,
            )
            self.combined_dim = self.prototype_head.output_dim  # default 1024
            self.combiner = nn.Sequential(
                nn.Linear(descriptor_dim + self.prototype_head.output_dim, self.combined_dim),
                nn.LayerNorm(self.combined_dim),
            )
        else:
            self.prototype_head = None
            self.combined_dim = descriptor_dim
            self.combiner = None

        # === Domain Adversarial Module ===
        if enable_domain_adversarial:
            self.domain_module = DomainAdversarialModule(
                feature_dim=descriptor_dim,
                num_domains=num_domains,
                lambda_target=0.1,
                lambda_schedule_epochs=20
            )
        else:
            self.domain_module = None
        
        # === Rotation Regression Head ===
        if enable_rotation:
            self.rotation_head = RotationRegressionHead(
                feature_dim=descriptor_dim,
                use_regression=True
            )
            self.rotation_augmentor = RotationAugmentor(p=0.5)
        else:
            self.rotation_head = None
            self.rotation_augmentor = None
        
        # === Altitude-Aware Pooling ===
        if enable_altitude_aware:
            self.altitude_pooling = AltitudeAwarePooling(
                num_levels=4,
                feature_dim=descriptor_dim
            )
        else:
            self.altitude_pooling = None
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights for non-pretrained modules."""
        for name, module in self.named_modules():
            if 'backbone' in name:
                continue  # Skip backbone (pretrained)
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
    
    def encode(
        self,
        images: torch.Tensor,
        altitude: Optional[torch.Tensor] = None,
        return_features: bool = False,
        viewpoint: str = 'drone',
    ) -> Dict[str, torch.Tensor]:
        """
        Encode images to descriptors.

        Args:
            images: Input images [B, 3, H, W]
            altitude: Optional UAV altitude [B, 1]
            return_features: Whether to return intermediate features
            viewpoint: 'drone' or 'satellite' (for LBW block weight selection)

        Returns:
            dict with:
                - descriptor: Global descriptor [B, descriptor_dim]
                - log_var: Uncertainty (if enabled) [B]
                - confidence: Confidence score (if enabled) [B]
                - features: Spatial features (if return_features) [B, C, H, W]
        """
        # Backbone feature extraction
        if self.use_lbw:
            features, pyramid = self.backbone(images, viewpoint=viewpoint)
        else:
            features, pyramid = self.backbone(images)
        
        # Altitude-aware multi-scale fusion (if enabled)
        if self.enable_altitude_aware and altitude is not None and self.altitude_pooling is not None:
            features = self.altitude_pooling(pyramid, altitude)
        
        # Global Average Pooling
        gap_features = self.gap(features).flatten(1)  # [B, C]

        # Geometric Layout Features (optional)
        if self.enable_geometric_layout and self.gle is not None:
            geo_features, _ = self.gle(features)  # [B, C]
            fused = self.fusion(torch.cat([gap_features, geo_features], dim=-1))
        else:
            fused = self.fusion(gap_features)
        
        # Generate descriptor with uncertainty
        if self.enable_uncertainty:
            descriptor, log_var, confidence = self.descriptor_head(fused)
            output = {
                'descriptor': descriptor,
                'log_var': log_var,
                'confidence': confidence
            }
        else:
            descriptor = self.descriptor_head(fused)
            descriptor = F.normalize(descriptor, dim=-1)
            output = {'descriptor': descriptor}

        # Phase 2: prototype part head + combiner. The combined descriptor
        # replaces 'descriptor' as the primary retrieval output; the global
        # branch's vector is kept under 'global_descriptor' and the part
        # branch under 'part_descriptor' so the Phase 2 loss can read them.
        if self.enable_prototype_head and self.prototype_head is not None:
            part_descriptor = self.prototype_head(features, viewpoint=viewpoint)
            global_descriptor = output['descriptor']
            combined = self.combiner(torch.cat([global_descriptor, part_descriptor], dim=-1))
            combined = F.normalize(combined, dim=-1)
            output['global_descriptor'] = global_descriptor
            output['part_descriptor'] = part_descriptor
            output['descriptor'] = combined
        
        if return_features:
            output['features'] = features
            output['gap_features'] = gap_features
            if self.enable_geometric_layout and self.gle is not None:
                output['geo_features'] = geo_features

        return output
    
    def forward(
        self,
        query_images: torch.Tensor,
        reference_images: Optional[torch.Tensor] = None,
        domain_labels: Optional[torch.Tensor] = None,
        altitude: Optional[torch.Tensor] = None,
        apply_rotation_aug: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Full forward pass for training.
        
        Args:
            query_images: Query (UAV) images [B, 3, H, W]
            reference_images: Reference (satellite) images [B, 3, H, W]
            domain_labels: Domain labels for adversarial training [B]
            altitude: UAV altitude [B, 1]
            apply_rotation_aug: Whether to apply rotation augmentation
            
        Returns:
            dict with all outputs needed for loss computation
        """
        outputs = {}
        
        # Rotation augmentation (if training)
        rotation_angles = None
        if apply_rotation_aug and self.rotation_augmentor is not None:
            query_augmented, rotation_angles = self.rotation_augmentor(query_images)
            outputs['rotation_angles'] = rotation_angles
        else:
            query_augmented = query_images
        
        # Encode query
        query_out = self.encode(query_images, altitude, return_features=True, viewpoint='drone')
        outputs['query_descriptor'] = query_out['descriptor']
        outputs['query_features'] = query_out['features']

        if self.enable_uncertainty:
            outputs['query_log_var'] = query_out['log_var']
            outputs['query_confidence'] = query_out['confidence']

        # Phase 2: forward aux descriptors so Phase2LossBundle can find them.
        if self.enable_prototype_head:
            outputs['query_global_descriptor'] = query_out['global_descriptor']
            outputs['query_part_descriptor'] = query_out['part_descriptor']
        
        # Encode augmented query (for rotation consistency loss)
        if rotation_angles is not None:
            aug_out = self.encode(query_augmented, altitude)
            outputs['augmented_descriptor'] = aug_out['descriptor']
        
        # Encode reference
        if reference_images is not None:
            ref_out = self.encode(reference_images, return_features=True, viewpoint='satellite')
            outputs['reference_descriptor'] = ref_out['descriptor']
            outputs['reference_features'] = ref_out['features']
            
            if self.enable_uncertainty:
                outputs['reference_log_var'] = ref_out['log_var']
                outputs['reference_confidence'] = ref_out['confidence']

            if self.enable_prototype_head:
                outputs['reference_global_descriptor'] = ref_out['global_descriptor']
                outputs['reference_part_descriptor'] = ref_out['part_descriptor']

            # Rotation prediction
            if self.rotation_head is not None:
                pred_theta, rot_confidence = self.rotation_head(
                    query_out['descriptor'],
                    ref_out['descriptor']
                )
                outputs['pred_rotation'] = pred_theta
                outputs['rotation_confidence'] = rot_confidence
        
        # Domain adversarial
        if self.domain_module is not None and domain_labels is not None:
            domain_logits, spatial_domain_logits = self.domain_module(
                query_out['descriptor'],
                query_out['features']
            )
            outputs['domain_logits'] = domain_logits
            outputs['spatial_domain_logits'] = spatial_domain_logits
        
        return outputs
    
    @torch.no_grad()
    def retrieve(
        self,
        query_images: torch.Tensor,
        database_descriptors: torch.Tensor,
        k: int = 10,
        use_uncertainty_weighting: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Retrieve top-K candidates from database.
        
        Args:
            query_images: Query images [B, 3, H, W]
            database_descriptors: Pre-computed database descriptors [N, descriptor_dim]
            k: Number of candidates to retrieve
            use_uncertainty_weighting: Weight similarity by confidence
            
        Returns:
            dict with:
                - indices: Top-K indices [B, K]
                - similarities: Similarity scores [B, K]
                - confidences: Query confidences [B]
        """
        was_training = self.training
        self.eval()
        
        # Encode query
        query_out = self.encode(query_images)
        query_desc = query_out['descriptor']  # [B, D]
        
        # Ensure database is on same device
        database_descriptors = database_descriptors.to(query_desc.device)
        
        # Compute cosine similarity
        similarity = torch.mm(query_desc, database_descriptors.t())  # [B, N]
        
        # Weight by confidence if enabled
        if use_uncertainty_weighting and self.enable_uncertainty:
            confidence = query_out['confidence'].unsqueeze(-1)  # [B, 1]
            similarity = similarity * confidence
        
        # Top-K retrieval
        top_k_sim, top_k_idx = similarity.topk(k, dim=-1)
        
        output = {
            'indices': top_k_idx,
            'similarities': top_k_sim
        }
        
        if self.enable_uncertainty:
            output['confidences'] = query_out['confidence']
        
        if was_training:
            self.train()
        
        return output
    
    def update_domain_lambda(self, epoch: int) -> float:
        """Update domain adversarial lambda based on epoch."""
        if self.domain_module is not None:
            return self.domain_module.update_lambda(epoch)
        return 0.0
    
    @torch.no_grad()
    def extract_database_descriptors(
        self,
        dataloader: torch.utils.data.DataLoader,
        device: torch.device,
        verbose: bool = True
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Pre-compute descriptors for entire database.
        
        Args:
            dataloader: DataLoader for database images
            device: Device to use
            verbose: Whether to show progress
            
        Returns:
            descriptors: All database descriptors [N, descriptor_dim]
            confidences: Confidence scores [N] (if uncertainty enabled)
        """
        was_training = self.training
        self.eval()
        
        all_descriptors = []
        all_confidences = [] if self.enable_uncertainty else None
        
        if verbose:
            from tqdm import tqdm
            dataloader = tqdm(dataloader, desc="Extracting database descriptors")
        
        for batch in dataloader:
            if isinstance(batch, dict):
                images = batch.get('reference', batch.get('image')).to(device)
            else:
                images = batch[0].to(device)
            
            out = self.encode(images)
            all_descriptors.append(out['descriptor'].cpu())
            
            if self.enable_uncertainty:
                all_confidences.append(out['confidence'].cpu())
        
        descriptors = torch.cat(all_descriptors, dim=0)
        confidences = torch.cat(all_confidences, dim=0) if all_confidences else None
        
        if was_training:
            self.train()
        
        return descriptors, confidences
    
    def get_trainable_params(self, lr: float, backbone_lr_scale: float = 0.1,
                             lbw_lr_multiplier: float = 10.0):
        """
        Get parameter groups with different learning rates.

        Args:
            lr: Base learning rate
            backbone_lr_scale: Scale factor for backbone learning rate
            lbw_lr_multiplier: LR multiplier for LBW block weights (need to move faster)

        Returns:
            List of parameter groups for optimizer
        """
        backbone_params = []
        lbw_params = []
        other_params = []

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if 'block_fusion' in name:
                lbw_params.append(param)
            elif 'backbone' in name:
                backbone_params.append(param)
            else:
                other_params.append(param)

        groups = [
            {'params': backbone_params, 'lr': lr * backbone_lr_scale, 'name': 'backbone'},
            {'params': other_params, 'lr': lr, 'name': 'other'},
        ]
        if lbw_params:
            groups.append({'params': lbw_params, 'lr': lr * lbw_lr_multiplier, 'name': 'lbw_weights'})
        return groups


def build_coarse_localizer(cfg) -> CoarseLocalizer:
    """Build coarse localizer from config."""
    stage1_cfg = cfg.model.stage1

    # Pooling config (optional, defaults to gem)
    pooling_cfg = getattr(stage1_cfg, 'pooling', None)
    if pooling_cfg is None:
        pooling_type = 'gem'
        gem_p = 3.0
        ggem_groups = 16
    else:
        pooling_type = pooling_cfg.get('type', 'gem')
        gem_p = pooling_cfg.get('gem_p', 3.0)
        ggem_groups = pooling_cfg.get('ggem_groups', 16)

    # Image size (read from datasets config so backbone matches)
    try:
        input_size = cfg.datasets.input_size.query
        img_size = input_size[0] if isinstance(input_size, (list, tuple)) else input_size
    except AttributeError:
        img_size = 0

    return CoarseLocalizer(
        backbone=cfg.model.backbone,
        descriptor_dim=stage1_cfg.descriptor_dim,
        num_geometric_slots=getattr(stage1_cfg, 'geometric_layout', {}).get('num_slots', 8),
        num_domains=getattr(stage1_cfg, 'domain_adversarial', {}).get('num_domains', 4),
        enable_domain_adversarial=stage1_cfg.domain_adversarial.enabled,
        enable_rotation=stage1_cfg.rotation.enabled,
        enable_uncertainty=stage1_cfg.uncertainty.enabled,
        enable_altitude_aware=getattr(stage1_cfg, 'altitude_aware', {}).get('enabled', True),
        enable_geometric_layout=getattr(stage1_cfg, 'geometric_layout', {}).get('enabled', True),
        enable_prototype_head=getattr(stage1_cfg, 'prototype_head', {}).get('enabled', False),
        prototype_num_parts=getattr(stage1_cfg, 'prototype_head', {}).get('num_parts', 8),
        prototype_part_dim=getattr(stage1_cfg, 'prototype_head', {}).get('part_dim', 128),
        prototype_warmstart_path=getattr(stage1_cfg, 'prototype_head', {}).get('warmstart_path', None),
        # Phase 3 (plan §3.1)
        enable_lora=getattr(stage1_cfg, 'lora', {}).get('enabled', False),
        lora_rank=getattr(stage1_cfg, 'lora', {}).get('rank', 8),
        lora_alpha=getattr(stage1_cfg, 'lora', {}).get('alpha', None),
        lora_dropout=getattr(stage1_cfg, 'lora', {}).get('dropout', 0.0),
        lora_blocks=tuple(getattr(stage1_cfg, 'lora', {}).get('blocks', ())) or None,
        enable_conv_adapter=getattr(stage1_cfg, 'conv_adapter', {}).get('enabled', False),
        conv_adapter_blocks=tuple(getattr(stage1_cfg, 'conv_adapter', {}).get('blocks', (12, 16, 20))),
        conv_adapter_reduction=getattr(stage1_cfg, 'conv_adapter', {}).get('reduction', 4),
        pretrained=cfg.model.pretrained,
        freeze_backbone_stages=getattr(cfg.model, 'freeze_backbone_stages', 0),
        pooling=pooling_type,
        gem_p=gem_p,
        ggem_groups=ggem_groups,
        img_size=img_size,
        use_lbw=getattr(stage1_cfg, 'use_learnable_block_weighting', False),
        lbw_viewpoint_specific=getattr(stage1_cfg, 'lbw_viewpoint_specific', True),
        lbw_init_mode=getattr(stage1_cfg, 'lbw_init_mode', 'uniform'),
        lbw_fusion_type=getattr(stage1_cfg, 'lbw_fusion_type', 'static'),
        lbw_fusion_mode=getattr(stage1_cfg, 'lbw_fusion_mode', 'learned'),
        lbw_attn_dim=getattr(stage1_cfg, 'lbw_attn_dim', 128),
        drop_path_rate=getattr(stage1_cfg, 'drop_path_rate', 0.0),
    )