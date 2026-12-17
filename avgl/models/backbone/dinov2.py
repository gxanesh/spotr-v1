"""
DINOv2 Backbone for AVGL++
Self-supervised ViT backbone with strong pretrained features for cross-view matching.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple
import timm

from .lora_adapter import LoRALinear, ConvAdapter3x3, tokens_to_spatial, spatial_to_tokens

from .efficientvit import FeaturePyramidNetwork


# Block indices for 4 evenly-spaced intermediate taps per model variant
_OUT_INDICES = {
    # DINOv2 (patch14)
    'vit_small_patch14_dinov2': (2, 5, 8, 11),    # 12 blocks
    'vit_base_patch14_dinov2': (2, 5, 8, 11),      # 12 blocks
    'vit_large_patch14_dinov2': (5, 11, 17, 23),    # 24 blocks
    'vit_giant_patch14_dinov2': (9, 19, 29, 39),    # 40 blocks
    # DINOv3 (patch16)
    'vit_small_patch16_dinov3': (2, 5, 8, 11),     # 12 blocks
    'vit_base_patch16_dinov3': (2, 5, 8, 11),      # 12 blocks
    'vit_large_patch16_dinov3': (5, 11, 17, 23),    # 24 blocks
    'vit_huge_plus_patch16_dinov3': (7, 15, 23, 31),# 32 blocks
}


# Number of blocks per model variant
_NUM_BLOCKS = {
    'vit_small_patch14_dinov2': 12,
    'vit_base_patch14_dinov2': 12,
    'vit_large_patch14_dinov2': 24,
    'vit_giant_patch14_dinov2': 40,
    'vit_small_patch16_dinov3': 12,
    'vit_base_patch16_dinov3': 12,
    'vit_large_patch16_dinov3': 24,
    'vit_huge_plus_patch16_dinov3': 32,
}


class LearnableBlockFusion(nn.Module):
    """
    Learnable Block Weighting (LBW) for Vision Transformers.

    Instead of selecting fixed intermediate blocks, fuses ALL block outputs
    with learned softmax weights. Optionally uses separate weight sets for
    drone and satellite streams, since informative blocks may differ across
    viewpoints in cross-view geo-localization.
    """

    def __init__(self, num_blocks: int = 24, use_viewpoint_specific: bool = True,
                 init_mode: str = 'uniform', fusion_mode: str = 'learned'):
        """
        Args:
            num_blocks: Number of transformer blocks
            use_viewpoint_specific: Separate weights for drone vs satellite
            init_mode: 'uniform' (equal weights) or 'cka_guided' (from CKA analysis)
            fusion_mode: 'learned' (trainable softmax weights, default),
                'frozen_uniform' (fixed 1/N block-average, no params — §7.1 baseline),
                'final_block' (use only the last block; NO fusion — §7.3 ablation).
        """
        super().__init__()
        self.num_blocks = num_blocks
        self.use_viewpoint_specific = use_viewpoint_specific
        self.fusion_mode = fusion_mode

        if init_mode == 'cka_guided':
            drone_init, sat_init = self._load_cka_init(num_blocks)
        else:
            drone_init = torch.ones(num_blocks) / num_blocks
            sat_init = torch.ones(num_blocks) / num_blocks

        if fusion_mode != 'learned':
            # No trainable fusion params: frozen uniform / final-block baselines.
            print(f"LBW fusion_mode={fusion_mode} (no trainable block weights)")
        elif use_viewpoint_specific:
            self.drone_weights = nn.Parameter(drone_init)
            self.satellite_weights = nn.Parameter(sat_init)
        else:
            self.shared_weights = nn.Parameter(drone_init)

    @staticmethod
    def _load_cka_init(num_blocks):
        """Load CKA-guided init weights from analysis outputs."""
        import numpy as np
        from pathlib import Path
        analysis_dir = Path(__file__).parent.parent.parent.parent / 'analysis'
        try:
            drone_w = torch.tensor(np.load(analysis_dir / 'cka_init_weights_drone.npy'),
                                   dtype=torch.float32)
            sat_w = torch.tensor(np.load(analysis_dir / 'cka_init_weights_satellite.npy'),
                                 dtype=torch.float32)
            # Pad/truncate to num_blocks
            if len(drone_w) != num_blocks:
                drone_w = torch.ones(num_blocks) / num_blocks
                sat_w = torch.ones(num_blocks) / num_blocks
            print(f"LBW: CKA-guided init loaded (drone top: {drone_w.topk(3).indices.tolist()}, "
                  f"sat top: {sat_w.topk(3).indices.tolist()})")
            return drone_w, sat_w
        except FileNotFoundError:
            print("LBW: CKA init files not found, falling back to uniform")
            return torch.ones(num_blocks) / num_blocks, torch.ones(num_blocks) / num_blocks

    def forward(self, block_features: List[torch.Tensor], viewpoint: str = 'drone'):
        """
        Fuse all block features with learned weights.

        Args:
            block_features: list of num_blocks tensors, each [B, C, H, W]
            viewpoint: 'drone' or 'satellite' (selects weight set)

        Returns:
            fused: [B, C, H, W] weighted sum of block features
            weights: softmax-normalized weights for logging
        """
        dev = block_features[0].device
        if self.fusion_mode == 'final_block':
            # No fusion: use only the last block (standard DINOv2 last-layer output).
            weights = torch.zeros(self.num_blocks, device=dev); weights[-1] = 1.0
            return block_features[-1], weights
        if self.fusion_mode == 'frozen_uniform':
            weights = torch.ones(self.num_blocks, device=dev) / self.num_blocks
        else:  # 'learned'
            w = self.drone_weights if (self.use_viewpoint_specific and viewpoint == 'drone') \
                else (self.satellite_weights if self.use_viewpoint_specific else self.shared_weights)
            weights = torch.softmax(w, dim=0)
        stacked = torch.stack(block_features, dim=0)  # [N_blocks, B, C, H, W]
        fused = (weights.view(self.num_blocks, 1, 1, 1, 1) * stacked).sum(0)  # [B, C, H, W]
        return fused, weights

    def get_weights(self) -> dict:
        """Return current weights for logging."""
        import numpy as np
        if self.fusion_mode != 'learned':
            w = np.zeros(self.num_blocks, dtype=np.float32)
            if self.fusion_mode == 'final_block':
                w[-1] = 1.0
            else:
                w[:] = 1.0 / self.num_blocks
            return {'shared': w}
        result = {}
        if self.use_viewpoint_specific:
            result['drone'] = torch.softmax(self.drone_weights, dim=0).detach().cpu().numpy()
            result['satellite'] = torch.softmax(self.satellite_weights, dim=0).detach().cpu().numpy()
        else:
            result['shared'] = torch.softmax(self.shared_weights, dim=0).detach().cpu().numpy()
        return result


class AttentionBlockFusion(nn.Module):
    """
    Input-dependent attention over transformer blocks (LBW Exp E).

    Replaces LBW's static per-viewpoint weight vector with image-conditioned
    weights: each image's block weights are computed from the dot product of
    a learned viewpoint query against the pooled block features. Keeps
    viewpoint conditioning discrete (drone vs satellite picks a different
    query) but lifts static gating to dynamic gating.
    """

    def __init__(self, num_blocks: int = 24, embed_dim: int = 1024,
                 attn_dim: int = 128, use_viewpoint_specific: bool = True):
        super().__init__()
        self.num_blocks = num_blocks
        self.attn_dim = attn_dim
        self.use_viewpoint_specific = use_viewpoint_specific
        self.scale = attn_dim ** -0.5

        self.k_proj = nn.Linear(embed_dim, attn_dim, bias=False)
        init_std = attn_dim ** -0.5
        if use_viewpoint_specific:
            self.q_drone = nn.Parameter(torch.randn(attn_dim) * init_std)
            self.q_satellite = nn.Parameter(torch.randn(attn_dim) * init_std)
        else:
            self.q_shared = nn.Parameter(torch.randn(attn_dim) * init_std)

        self._last_weights = {'drone': None, 'satellite': None, 'shared': None}

    def forward(self, block_features: List[torch.Tensor], viewpoint: str = 'drone'):
        stacked = torch.stack(block_features, dim=1)  # [B, N, C, H, W]
        B, N, C, H, W = stacked.shape
        pooled = stacked.mean(dim=(3, 4))             # [B, N, C]
        keys = self.k_proj(pooled)                    # [B, N, attn_dim]

        if self.use_viewpoint_specific:
            q = self.q_drone if viewpoint == 'drone' else self.q_satellite
        else:
            q = self.q_shared

        scores = torch.einsum('bnd,d->bn', keys, q) * self.scale  # [B, N]
        weights = scores.softmax(dim=-1)                          # [B, N]

        with torch.no_grad():
            key = viewpoint if self.use_viewpoint_specific else 'shared'
            self._last_weights[key] = weights.mean(dim=0).detach().cpu().numpy()

        fused = (weights.view(B, N, 1, 1, 1) * stacked).sum(dim=1)  # [B, C, H, W]
        return fused, weights

    def get_weights(self) -> dict:
        """Return batch-mean attention weights from the last forward pass."""
        result = {}
        if self.use_viewpoint_specific:
            for k in ('drone', 'satellite'):
                if self._last_weights[k] is not None:
                    result[k] = self._last_weights[k]
        else:
            if self._last_weights['shared'] is not None:
                result['shared'] = self._last_weights['shared']
        return result


class DINOv2Backbone(nn.Module):
    """
    DINOv2 backbone via timm with synthetic multi-scale pyramid.

    DINOv2 ViTs output single-resolution patch tokens. We tap 4 intermediate
    blocks at different depths and downsample spatially to build a proper
    pyramid for FPN and AltitudeAwarePooling.
    """

    def __init__(
        self,
        model_name: str = 'vit_base_patch14_dinov2',
        pretrained: bool = True,
        output_stride: int = 14,
        out_channels: int = 512,
        freeze_stages: int = 0,
        img_size: int = 0,
        drop_path_rate: float = 0.0,
    ):
        super().__init__()

        self.model_name = model_name
        self.out_channels = out_channels

        # Auto-detect patch size from model name and set img_size accordingly
        if img_size == 0:
            if 'patch16' in model_name:
                img_size = 384   # 384/16 = 24 patches
            else:
                img_size = 392   # 392/14 = 28 patches (DINOv2 patch14)

        # Look up out_indices; strip pretrained tag (e.g. ".sat493m") for lookup
        base_name = model_name.split('.')[0]
        out_indices = _OUT_INDICES.get(base_name, (2, 5, 8, 11))

        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=out_indices,
            img_size=img_size,
            drop_path_rate=drop_path_rate,
        )

        embed_dim = self.backbone.feature_info.channels()[-1]

        # Per-level projection: embed_dim → out_channels
        self.level_projs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(embed_dim, out_channels, 1),
                nn.BatchNorm2d(out_channels),
                nn.GELU(),
            )
            for _ in range(4)
        ])

        # Downsample factors for synthetic pyramid: 1x, 2x, 4x, 4x
        # At img_size=392: 28 → 28, 14, 7, 7
        self.downsample_factors = [1, 2, 4, 4]

        # FPN for top-down fusion
        self.fpn = FeaturePyramidNetwork(
            in_channels_list=[out_channels] * 4,
            out_channels=out_channels,
        )

        # Final projection (match EfficientViT interface)
        self.proj = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

        if freeze_stages > 0:
            self._freeze_stages(freeze_stages)

    def _freeze_stages(self, num_stages: int):
        """Freeze early transformer blocks."""
        for name, param in self.backbone.named_parameters():
            # Freeze patch_embed and first num_stages blocks
            if 'patch_embed' in name:
                param.requires_grad = False
            elif 'blocks.' in name:
                block_idx = int(name.split('blocks.')[1].split('.')[0])
                if block_idx < num_stages:
                    param.requires_grad = False

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Forward pass.

        Args:
            x: Input tensor [B, 3, H, W] where H, W are divisible by 14

        Returns:
            features: Main feature map [B, out_channels, H', W']
            pyramid: 4-level feature pyramid for FPN/altitude pooling
        """
        # Extract multi-depth features (all same spatial resolution)
        raw_features = self.backbone(x)  # list of 4 × [B, embed_dim, H/14, W/14]

        # Build synthetic multi-scale pyramid
        pyramid_inputs = []
        for i, (feat, proj) in enumerate(zip(raw_features, self.level_projs)):
            projected = proj(feat)  # [B, out_channels, H/14, W/14]
            factor = self.downsample_factors[i]
            if factor > 1:
                h, w = projected.shape[2], projected.shape[3]
                target_h, target_w = max(h // factor, 1), max(w // factor, 1)
                projected = F.adaptive_avg_pool2d(projected, (target_h, target_w))
            pyramid_inputs.append(projected)

        # FPN top-down fusion
        fpn_features = self.fpn(pyramid_inputs)

        # Main output from highest-resolution level
        features = self.proj(fpn_features[0])

        return features, fpn_features

    def get_output_dim(self) -> int:
        return self.out_channels


class DINOv2LBWBackbone(nn.Module):
    """
    DINOv2 backbone with Learnable Block Weighting (LBW).

    Hooks into ALL transformer blocks and fuses their outputs with
    learned softmax weights, instead of tapping only 4 fixed blocks.
    Supports viewpoint-specific weights for drone vs satellite streams.
    """

    def __init__(
        self,
        model_name: str = 'vit_large_patch14_dinov2',
        pretrained: bool = True,
        out_channels: int = 512,
        freeze_stages: int = 0,
        img_size: int = 0,
        lbw_viewpoint_specific: bool = True,
        lbw_init_mode: str = 'uniform',
        lbw_fusion_type: str = 'static',
        lbw_fusion_mode: str = 'learned',   # 'learned' | 'frozen_uniform' | 'final_block' (§7.3 ablation)
        lbw_attn_dim: int = 128,
        use_gradient_checkpointing: bool = True,
        # Phase 3: Conv-LoRA + Conv adapters (plan §3.1)
        enable_lora: bool = False,
        lora_rank: int = 8,
        lora_alpha: Optional[float] = None,
        lora_dropout: float = 0.0,
        lora_blocks: Optional[Tuple[int, ...]] = None,  # default: late 8 blocks
        enable_conv_adapter: bool = False,
        conv_adapter_blocks: Tuple[int, ...] = (12, 16, 20),
        conv_adapter_reduction: int = 4,
        enable_pyramid: bool = True,
        drop_path_rate: float = 0.0,
    ):
        super().__init__()

        self.model_name = model_name
        self.out_channels = out_channels
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.enable_pyramid = enable_pyramid

        if img_size == 0:
            img_size = 384 if 'patch16' in model_name else 392

        base_name = model_name.split('.')[0]
        num_blocks = _NUM_BLOCKS.get(base_name, 24)
        self.num_blocks = num_blocks

        # Load full model (NOT features_only — we need all blocks).
        # ``drop_path_rate`` triggers timm's linear-schedule stochastic depth
        # across transformer blocks: 0 at block 0, ``drop_path_rate`` at the
        # deepest block. Only takes effect in train() mode.
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            img_size=img_size,
            num_classes=0,  # Remove classification head
            drop_path_rate=drop_path_rate,
        )

        embed_dim = self.backbone.embed_dim
        self.embed_dim = embed_dim
        self.img_size = img_size
        self.patch_size = self.backbone.patch_embed.patch_size[0]

        # Block fusion: static LBW (Exp B/C/D) or input-dependent attention (Exp E)
        self.lbw_fusion_type = lbw_fusion_type
        if lbw_fusion_type == 'attention':
            self.block_fusion = AttentionBlockFusion(
                num_blocks=num_blocks,
                embed_dim=embed_dim,
                attn_dim=lbw_attn_dim,
                use_viewpoint_specific=lbw_viewpoint_specific,
            )
        else:
            self.block_fusion = LearnableBlockFusion(
                num_blocks=num_blocks,
                use_viewpoint_specific=lbw_viewpoint_specific,
                init_mode=lbw_init_mode,
                fusion_mode=lbw_fusion_mode,
            )

        # Projection from embed_dim to out_channels (spatial)
        self.proj = nn.Sequential(
            nn.Conv2d(embed_dim, out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

        # FPN for pyramid (using fused features at different downsample levels).
        # Only instantiated when the downstream model actually consumes the
        # pyramid (i.e. altitude-aware pooling). When unused, instantiating
        # leaves ~42 params getting zero gradient, which forces DDP
        # find_unused_parameters=True and creates step-divergent reducer
        # bucketization risks. Skip when not needed.
        if self.enable_pyramid:
            self.fpn_projs = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(out_channels, out_channels, 1),
                    nn.BatchNorm2d(out_channels),
                    nn.GELU(),
                )
                for _ in range(4)
            ])
            self.downsample_factors = [1, 2, 4, 4]

            self.fpn = FeaturePyramidNetwork(
                in_channels_list=[out_channels] * 4,
                out_channels=out_channels,
            )
        else:
            self.fpn_projs = None
            self.downsample_factors = None
            self.fpn = None

        # Hook storage (must exist before any other hook registration so
        # _register_all_hooks doesn't clobber a non-empty list).
        self._block_outputs = []
        self._hooks = []

        # Phase 3 — Conv adapters first, so their forward hooks fire BEFORE
        # the LBW collection hooks. This way the LBW fusion sees the
        # adapted post-block features (and the downstream transformer
        # blocks also receive the modified tokens — the adapter's effect
        # propagates forward).
        self.enable_conv_adapter = bool(enable_conv_adapter)
        self.conv_adapters = nn.ModuleDict()
        self._conv_adapter_hooks = []
        if self.enable_conv_adapter:
            grid_size = img_size // self.patch_size
            for idx in conv_adapter_blocks:
                if not 0 <= idx < num_blocks:
                    raise ValueError(f"conv_adapter block index {idx} out of range [0, {num_blocks})")
                adapter = ConvAdapter3x3(channels=embed_dim, reduction=conv_adapter_reduction)
                self.conv_adapters[f'block_{idx:02d}'] = adapter
                hook = self.backbone.blocks[idx].register_forward_hook(
                    self._make_conv_adapter_hook(adapter, embed_dim, grid_size)
                )
                self._conv_adapter_hooks.append(hook)

        # LBW collection hooks (run AFTER conv adapter hooks at the same block).
        self._register_all_hooks()

        # Phase 3 — LoRA. Swaps the qkv / proj nn.Linear in each target block
        # with a LoRALinear wrapper; freezes the base linears so only the
        # rank-r update trains. Does NOT register hooks — the LoRA wrapper
        # changes the module's forward directly.
        self.enable_lora = bool(enable_lora)
        if self.enable_lora:
            target_blocks = lora_blocks if lora_blocks is not None else tuple(range(max(0, num_blocks - 8), num_blocks))
            for idx in target_blocks:
                if not 0 <= idx < num_blocks:
                    raise ValueError(f"lora block index {idx} out of range [0, {num_blocks})")
                block = self.backbone.blocks[idx]
                attn = block.attn
                if hasattr(attn, 'qkv') and isinstance(attn.qkv, nn.Linear):
                    attn.qkv = LoRALinear(attn.qkv, rank=lora_rank, alpha=lora_alpha, dropout=lora_dropout)
                if hasattr(attn, 'proj') and isinstance(attn.proj, nn.Linear):
                    attn.proj = LoRALinear(attn.proj, rank=lora_rank, alpha=lora_alpha, dropout=lora_dropout)
            self._lora_blocks = tuple(target_blocks)
        else:
            self._lora_blocks = ()

        if freeze_stages > 0:
            self._freeze_stages(freeze_stages)

        if use_gradient_checkpointing:
            self.backbone.set_grad_checkpointing(True)

        # LBW taps per-block outputs via hooks BEFORE the inner DINOv2 final
        # norm — so backbone.norm.{weight,bias} compute output that nothing
        # consumes. Mark them non-trainable so DDP doesn't see them as
        # unused params (was forcing find_unused_parameters=True).
        if hasattr(self.backbone, 'norm'):
            for p in self.backbone.norm.parameters():
                p.requires_grad = False

    def _make_conv_adapter_hook(self, adapter: ConvAdapter3x3, embed_dim: int, grid_size: int):
        """Hook factory: replaces a transformer block's output with an adapter-refined version.

        Returns a forward hook that converts the block's (B, N+1, D) token
        tensor to spatial form, applies the conv adapter, and converts back.
        The modified output flows downstream (next block + later forward hooks
        including the LBW collection).
        """
        def hook_fn(module, inputs, output):
            spatial, cls_tokens = tokens_to_spatial(output, embed_dim, grid_size, cls_offset=1)
            spatial = adapter(spatial)
            return spatial_to_tokens(spatial, cls_tokens)
        return hook_fn

    def _register_all_hooks(self):
        """Register forward hooks on ALL transformer blocks."""
        for hook in self._hooks:
            hook.remove()
        self._hooks = []

        for i, block in enumerate(self.backbone.blocks):
            hook = block.register_forward_hook(self._make_hook(i))
            self._hooks.append(hook)

    def _make_hook(self, block_idx):
        def hook_fn(module, input, output):
            self._block_outputs.append(output)
        return hook_fn

    def _freeze_stages(self, num_stages: int):
        for name, param in self.backbone.named_parameters():
            if 'patch_embed' in name:
                param.requires_grad = False
            elif 'blocks.' in name:
                block_idx = int(name.split('blocks.')[1].split('.')[0])
                if block_idx < num_stages:
                    param.requires_grad = False

    def _tokens_to_spatial(self, tokens: torch.Tensor) -> torch.Tensor:
        """Convert (B, N+1, D) token tensor to (B, D, H, W) spatial map."""
        B = tokens.shape[0]
        grid_size = self.img_size // self.patch_size
        # Remove CLS token (index 0), reshape to spatial grid
        patch_tokens = tokens[:, 1:, :]  # (B, N, D)
        spatial = patch_tokens.transpose(1, 2).reshape(B, self.embed_dim, grid_size, grid_size)
        return spatial

    def forward(
        self, x: torch.Tensor, viewpoint: str = 'drone'
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Forward pass with learnable block weighting.

        Args:
            x: [B, 3, H, W]
            viewpoint: 'drone' or 'satellite' for viewpoint-specific weights

        Returns:
            features: [B, out_channels, H', W'] main feature map
            pyramid: 4-level feature pyramid
        """
        self._block_outputs = []

        # Forward through full model (hooks collect all block outputs)
        _ = self.backbone(x)

        # Convert all block outputs to spatial format
        spatial_blocks = []
        for block_out in self._block_outputs:
            spatial = self._tokens_to_spatial(block_out)
            spatial_blocks.append(spatial)

        # Learnable fusion across all blocks
        fused, weights = self.block_fusion(spatial_blocks, viewpoint=viewpoint)

        # Project to out_channels
        features = self.proj(fused)  # [B, out_channels, H', W']

        # Build synthetic pyramid from fused features (only when consumed
        # downstream — gated by enable_pyramid; see __init__).
        if not self.enable_pyramid:
            return features, []

        pyramid_inputs = []
        for i, proj in enumerate(self.fpn_projs):
            level = proj(features)
            factor = self.downsample_factors[i]
            if factor > 1:
                h, w = level.shape[2], level.shape[3]
                level = F.adaptive_avg_pool2d(level, (max(h // factor, 1), max(w // factor, 1)))
            pyramid_inputs.append(level)

        fpn_features = self.fpn(pyramid_inputs)

        return features, fpn_features

    def get_output_dim(self) -> int:
        return self.out_channels

    def get_block_weights(self) -> dict:
        """Return current learned block weights for logging."""
        return self.block_fusion.get_weights()
