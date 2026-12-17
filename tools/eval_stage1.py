#!/usr/bin/env python3
"""Stage 1 standalone evaluation (University-1652 / SUES-200).

Mirrors ``Trainer.validate()`` semantics — TTA hflip averaging, viewpoint-aware
LBW encoding, gallery-based eval over duplicate-label galleries (U-1652/SUES-200).

Supported datasets via ``--dataset``: ``university1652`` (in-domain) and
``sues200`` (zero-shot cross-domain). Pass ``--split`` to override the default
test split per dataset.

Usage
-----
    # University-1652 (same-area, drone -> satellite)
    python tools/eval_stage1.py --dataset university1652 \
        --checkpoint checkpoints/exp_C_lbw_viewpoint/best_model.pt \
        --config configs/experiments/exp_C_lbw_viewpoint.yaml \
        --data_dir /media/.../University-1652

    # SUES-200 (cross-area, drone -> satellite, multi-height)
    python tools/eval_stage1.py --dataset sues200 \
        --checkpoint outputs/.../best_model.pt --config configs/.../exp_r1push_loss.yaml \
        --data_dir /media/.../SUES-200 --sues_heights 150 200 250 300
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict

import torch
import torch.nn.functional as F
import yaml
from torch.amp import autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from avgl.datasets import (
    University1652Dataset,
    SUES200Dataset,
)
from avgl.datasets.transforms import build_transforms
from avgl.models.stage1 import CoarseLocalizer


_DEFAULT_SPLITS = {
    'university1652': 'test',
    'sues200': 'test',
}


def _build_dataset(args, val_query_transform, val_ref_transform):
    name = args.dataset
    if name == 'university1652':
        return University1652Dataset(
            root=args.data_dir,
            split=args.split or _DEFAULT_SPLITS[name],
            query_transform=val_query_transform,
            reference_transform=val_ref_transform,
        )
    if name == 'sues200':
        return SUES200Dataset(
            root=args.data_dir,
            split=args.split or _DEFAULT_SPLITS[name],
            heights=args.sues_heights,
            query_transform=val_query_transform,
            reference_transform=val_ref_transform,
        )
    raise ValueError(f"Unknown dataset: {name}")


def _detect_and_build_model(checkpoint_path: str, device: torch.device) -> CoarseLocalizer:
    """Build a CoarseLocalizer with architecture inferred from the checkpoint.

    The detection logic is intentionally identical to ``tools/eval_pipeline.py``
    so any new architecture supported there is supported here.
    """
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model_state = checkpoint['model_state_dict']

    fusion_key = 'fusion.0.weight'
    descriptor_dim = model_state[fusion_key].shape[0] if fusion_key in model_state else 768
    has_lbw = any('backbone.block_fusion' in k for k in model_state)
    is_attn_lbw = any('backbone.block_fusion.k_proj' in k for k in model_state)
    lbw_viewpoint = (
        any('backbone.block_fusion.drone_weights' in k for k in model_state)
        or any('backbone.block_fusion.q_drone' in k for k in model_state)
    )
    lbw_fusion_type = 'attention' if is_attn_lbw else 'static'
    lbw_attn_dim = 128
    if is_attn_lbw and 'backbone.block_fusion.k_proj.weight' in model_state:
        lbw_attn_dim = model_state['backbone.block_fusion.k_proj.weight'].shape[0]
    has_dinov2 = any('backbone.level_projs' in k for k in model_state) or has_lbw
    has_gem = 'gap.p' in model_state

    # Detect Phase-1-era architectural toggles from checkpoint keys.
    has_gle = any(k.startswith('gle.') for k in model_state)
    has_rotation_head = any(k.startswith('rotation_head.') for k in model_state)
    has_uncertainty = any('descriptor_head.uncertainty_head' in k for k in model_state)
    has_domain = any(k.startswith('domain_module.') for k in model_state)
    has_altitude = any('altitude_pooling' in k for k in model_state)
    # Phase 2: prototype/part head + combiner.
    has_prototype = any(k.startswith('prototype_head.') for k in model_state)
    proto_kwargs = {}
    if has_prototype:
        # Infer num_parts and part_dim from saved weights.
        proto_dim = model_state['prototype_head.prototypes'].shape  # [K, C]
        proto_kwargs['prototype_num_parts'] = int(proto_dim[0])
        # part_dim = output_dim / num_parts; output_dim from BNNeck linear
        bnneck_out = model_state['prototype_head.bnneck_drone.1.weight'].shape[0]
        proto_kwargs['prototype_part_dim'] = bnneck_out // proto_kwargs['prototype_num_parts']

    # Phase 3: LoRA + Conv adapters.
    lora_block_ids = sorted({
        int(k.split('.blocks.')[1].split('.')[0])
        for k in model_state if '.lora_A' in k and '.blocks.' in k
    })
    has_lora = len(lora_block_ids) > 0
    lora_kwargs = {}
    if has_lora:
        # Pick any LoRA A weight to infer rank.
        an_a = next(k for k in model_state if '.lora_A' in k)
        lora_kwargs['lora_rank'] = int(model_state[an_a].shape[0])
        lora_kwargs['lora_blocks'] = tuple(lora_block_ids)

    ca_block_ids = sorted({
        int(k.split('backbone.conv_adapters.block_')[1].split('.')[0])
        for k in model_state if 'backbone.conv_adapters.block_' in k
    })
    has_conv_adapter = len(ca_block_ids) > 0
    ca_kwargs = {}
    if has_conv_adapter:
        ca_kwargs['conv_adapter_blocks'] = tuple(ca_block_ids)
        # Infer reduction from a down-conv shape: [hidden, in, k, k]
        any_down = next(
            (k for k in model_state if 'conv_adapters' in k and '.down.weight' in k),
            None,
        )
        if any_down is not None:
            hidden, in_c = model_state[any_down].shape[:2]
            if in_c > 0 and hidden > 0:
                ca_kwargs['conv_adapter_reduction'] = max(1, in_c // hidden)

    # fusion input dim distinguishes GLE-on (descriptor_dim * 2) from GLE-off.
    if fusion_key in model_state:
        fusion_in = model_state[fusion_key].shape[1]
        gle_inferred = fusion_in == descriptor_dim * 2
        if gle_inferred != has_gle:
            # has_gle is the source of truth from raw keys
            pass

    if has_dinov2:
        model = CoarseLocalizer(
            backbone='vit_large_patch14_dinov2',
            descriptor_dim=descriptor_dim,
            enable_domain_adversarial=has_domain,
            enable_rotation=has_rotation_head,
            enable_uncertainty=has_uncertainty,
            enable_geometric_layout=has_gle,
            enable_altitude_aware=has_altitude,
            pretrained=False,
            freeze_backbone_stages=0,
            pooling='gem' if has_gem else 'gap',
            use_lbw=has_lbw,
            lbw_viewpoint_specific=lbw_viewpoint,
            lbw_fusion_type=lbw_fusion_type,
            lbw_attn_dim=lbw_attn_dim,
            enable_prototype_head=has_prototype,
            **proto_kwargs,
            enable_lora=has_lora,
            **lora_kwargs,
            enable_conv_adapter=has_conv_adapter,
            **ca_kwargs,
        )
    else:
        model = CoarseLocalizer(
            backbone='efficientvit_b1',
            descriptor_dim=descriptor_dim,
            enable_domain_adversarial=has_domain,
            enable_rotation=has_rotation_head,
            enable_uncertainty=has_uncertainty,
            enable_geometric_layout=has_gle,
            enable_altitude_aware=has_altitude,
            pretrained=False,
            pooling='gem' if has_gem else 'gap',
            enable_prototype_head=has_prototype,
            **proto_kwargs,
        )

    model.load_state_dict(model_state)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad = False

    proto_str = (
        f', PrototypePart(K={proto_kwargs["prototype_num_parts"]}, '
        f'dim={proto_kwargs["prototype_part_dim"]})'
        if has_prototype else ''
    )
    print(
        f"Loaded Stage 1: dim={descriptor_dim}, DINOv2={has_dinov2}, GeM={has_gem}, "
        f"LBW={has_lbw}{' (viewpoint-specific)' if lbw_viewpoint else ''}"
        f"{f' [attention, attn_dim={lbw_attn_dim}]' if is_attn_lbw else ''}, "
        f"GLE={has_gle}, Unc={has_uncertainty}, Rot={has_rotation_head}"
        f"{proto_str}"
    )
    return model


def _single_pos_metrics_from_rankings(
    rankings: torch.Tensor,
    correct_idx: torch.Tensor,
    n_gallery: int,
) -> Dict[str, float]:
    """R@{1,5,10,1%} and AP=mean(1/rank) for the single-positive case.

    Args:
        rankings:    [Q, top_k_kept] gallery indices sorted by descending sim.
        correct_idx: [Q] gallery index of the one correct match per query.
        n_gallery:   total gallery size (for R@1%).
    """
    Q = rankings.shape[0]
    out: Dict[str, float] = {}
    correct_2d = correct_idx.unsqueeze(1)
    for k in (1, 5, 10):
        if k > n_gallery:
            continue
        out[f'r@{k}'] = (rankings[:, :k] == correct_2d).any(dim=1).float().mean().item()
    k_1_percent = max(1, int(n_gallery * 0.01))
    out['r@1%'] = (rankings[:, :k_1_percent] == correct_2d).any(dim=1).float().mean().item()
    # AP for a single positive = 1 / rank of the correct match
    hit_mask = (rankings == correct_2d)
    has_hit = hit_mask.any(dim=1)
    # If correct is past the kept top-k, treat as rank = n_gallery (worst case)
    ranks = torch.where(
        has_hit,
        hit_mask.int().argmax(dim=1) + 1,
        torch.full((Q,), n_gallery, dtype=torch.long),
    ).float()
    out['ap'] = (1.0 / ranks).mean().item()
    return out


def _multi_pos_metrics_from_sim(
    sim: torch.Tensor,
    relevance: torch.Tensor,
) -> Dict[str, float]:
    """R@{1,5,10,1%} and mean AP for the multi-positive case (one query → many positives).

    Args:
        sim:       [Q, G] similarity matrix.
        relevance: [Q, G] float mask, 1.0 where gallery item is a positive for the query.
    """
    Q, G = sim.shape
    rankings = sim.argsort(dim=1, descending=True)
    out: Dict[str, float] = {}
    # Reorder relevance by ranking to get hit pattern along the ranked list.
    ranked_rel = torch.gather(relevance, 1, rankings)  # [Q, G]
    num_pos = relevance.sum(dim=1).clamp_min(1.0)
    for k in (1, 5, 10):
        if k > G:
            continue
        out[f'r@{k}'] = (ranked_rel[:, :k].sum(dim=1) > 0).float().mean().item()
    k_1_percent = max(1, int(G * 0.01))
    out['r@1%'] = (ranked_rel[:, :k_1_percent].sum(dim=1) > 0).float().mean().item()
    # Average precision per query: sum( precision@k * is_pos@k ) / num_positives.
    cum_pos = ranked_rel.cumsum(dim=1)  # [Q, G]
    arange = torch.arange(1, G + 1, dtype=torch.float, device=sim.device).unsqueeze(0)
    precision_at_k = cum_pos / arange
    ap_per_query = (precision_at_k * ranked_rel).sum(dim=1) / num_pos
    out['ap'] = ap_per_query.mean().item()
    return out


def _bidirectional_metrics(
    query_desc: torch.Tensor,
    ref_desc: torch.Tensor,
    labels: Optional[torch.Tensor],
) -> Dict[str, float]:
    """Compute Drone→Sat and Sat→Drone R@{1,5,10,1%} + AP.

    ``labels`` is per-sample. When it has duplicates (U-1652 / SUES-200), the
    Drone→Sat gallery is the de-duplicated set of unique reference samples
    (one per label), and the Sat→Drone direction is treated as multi-positive
    (each sat query has many drone positives sharing its label). When it's
    one-to-one (CVUSA / CVACT / VIGOR), both directions are single-positive
    diagonal matches.
    """
    query_desc = F.normalize(query_desc, dim=-1)
    ref_desc = F.normalize(ref_desc, dim=-1)
    multi_pos = labels is not None and len(labels.unique()) < len(labels)

    metrics: Dict[str, float] = {}

    if multi_pos:
        unique_labels = labels.unique()
        # Build deduplicated sat gallery (one ref per unique label).
        gallery_idx_in_ref = torch.stack([
            (labels == lbl).nonzero()[0].squeeze() for lbl in unique_labels
        ])
        gallery_sat = ref_desc[gallery_idx_in_ref]  # [n_gallery, D]
        n_gallery = gallery_sat.shape[0]
        n_query = query_desc.shape[0]

        # === Drone -> Sat (single positive per drone) ===
        sim_d2s = query_desc @ gallery_sat.t()  # [n_query, n_gallery]
        # query_labels -> position in unique_labels
        label_to_idx = {lbl.item(): i for i, lbl in enumerate(unique_labels)}
        correct_idx = torch.tensor([label_to_idx[l.item()] for l in labels], device=sim_d2s.device)
        keep = min(n_gallery, 100)
        _, rankings = sim_d2s.topk(keep, dim=-1)
        d2s = _single_pos_metrics_from_rankings(rankings, correct_idx, n_gallery)

        # === Sat -> Drone (multi-positive per sat) ===
        # sat queries = the deduplicated gallery; gallery here = all drone descs.
        sim_s2d = gallery_sat @ query_desc.t()  # [n_gallery, n_query]
        # relevance: drone j is positive for sat query i iff labels[j] == unique_labels[i]
        relevance = (labels.unsqueeze(0) == unique_labels.unsqueeze(1)).float().to(sim_s2d.device)
        s2d = _multi_pos_metrics_from_sim(sim_s2d, relevance)

        metrics['gallery_size'] = float(n_gallery)
        metrics['query_count'] = float(n_query)
        metrics['s2d_gallery_size'] = float(n_query)  # drones become the gallery in S->D
        metrics['s2d_query_count'] = float(n_gallery)
        print(
            f"  [multi-pos eval] D->S: gallery={n_gallery} queries={n_query} | "
            f"S->D: gallery={n_query} queries={n_gallery}"
        )
        print(f"  Random chance R@1: D->S {100.0 / n_gallery:.3f}% | S->D {100.0 / n_query:.3f}%")
    else:
        # One-to-one diagonal eval (CVUSA / CVACT / VIGOR).
        sim_d2s = query_desc @ ref_desc.t()  # [N, N]
        N = sim_d2s.shape[0]
        diag = torch.arange(N, device=sim_d2s.device)
        keep = min(N, 100)
        _, rankings_d2s = sim_d2s.topk(keep, dim=-1)
        _, rankings_s2d = sim_d2s.t().topk(keep, dim=-1)
        d2s = _single_pos_metrics_from_rankings(rankings_d2s, diag, N)
        s2d = _single_pos_metrics_from_rankings(rankings_s2d, diag, N)
        metrics['gallery_size'] = float(N)
        metrics['query_count'] = float(N)
        metrics['s2d_gallery_size'] = float(N)
        metrics['s2d_query_count'] = float(N)
        print(f"  [diagonal eval] N={N}; both directions are 1-to-1.")

    for k, v in d2s.items():
        metrics[f'd2s_{k}'] = v
    for k, v in s2d.items():
        metrics[f's2d_{k}'] = v
    # Back-compat: keep flat 'r@1' / 'r@5' / 'r@10' / 'r@1%' / 'ap' as D->S so
    # the WandB log-parser and existing scripts keep working.
    for k, v in d2s.items():
        metrics[k] = v
    return metrics


@torch.no_grad()
def run_eval(args: argparse.Namespace) -> Dict[str, float]:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = _detect_and_build_model(args.checkpoint, device)
    use_lbw = bool(getattr(model, 'use_lbw', False))

    with open(args.config, 'r') as f:
        cfg_dict = yaml.safe_load(f)
    _, val_ref_transform = build_transforms(cfg_dict, split='val')
    val_query_transform = build_transforms(cfg_dict, split='val')[0]

    dataset = _build_dataset(args, val_query_transform, val_ref_transform)
    print(f"Dataset: {dataset}")

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    all_query_desc = []
    all_ref_desc = []
    all_labels = []

    for batch in tqdm(loader, desc='val/u1652'):
        query_images = batch['query'].to(device, non_blocking=True)
        reference_images = batch['reference'].to(device, non_blocking=True)
        if 'label' in batch:
            all_labels.append(batch['label'])

        with autocast('cuda', enabled=args.amp):
            if use_lbw:
                q_out = model.encode(query_images, viewpoint='drone')
                q_flip = model.encode(torch.flip(query_images, dims=[3]), viewpoint='drone')
                r_out = model.encode(reference_images, viewpoint='satellite')
                r_flip = model.encode(torch.flip(reference_images, dims=[3]), viewpoint='satellite')
            else:
                q_out = model.encode(query_images)
                q_flip = model.encode(torch.flip(query_images, dims=[3]))
                r_out = model.encode(reference_images)
                r_flip = model.encode(torch.flip(reference_images, dims=[3]))

            q_desc = F.normalize(q_out['descriptor'] + q_flip['descriptor'], dim=-1)
            r_desc = F.normalize(r_out['descriptor'] + r_flip['descriptor'], dim=-1)

        all_query_desc.append(q_desc.cpu())
        all_ref_desc.append(r_desc.cpu())

    query_desc = torch.cat(all_query_desc, dim=0)
    ref_desc = torch.cat(all_ref_desc, dim=0)
    labels = torch.cat(all_labels, dim=0) if all_labels else None

    metrics = _bidirectional_metrics(query_desc, ref_desc, labels)

    n_check = min(100, len(query_desc))
    q_norm = F.normalize(query_desc[:n_check], dim=-1)
    r_norm = F.normalize(ref_desc[:n_check], dim=-1)
    sim = torch.mm(q_norm, r_norm.t())
    if labels is not None:
        check_labels = labels[:n_check]
        pos_mask = check_labels.unsqueeze(0) == check_labels.unsqueeze(1)
    else:
        pos_mask = torch.eye(n_check, dtype=torch.bool)
    neg_mask = ~pos_mask
    if pos_mask.sum() > 0:
        metrics['val_pos_sim'] = sim[pos_mask].mean().item()
    if neg_mask.sum() > 0:
        metrics['val_neg_sim'] = sim[neg_mask].mean().item()
        metrics['val_sim_gap'] = metrics.get('val_pos_sim', 0.0) - metrics['val_neg_sim']

    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description='Stage 1 standalone eval')
    parser.add_argument('--checkpoint', required=True, type=str)
    parser.add_argument('--config', required=True, type=str)
    parser.add_argument('--data_dir', required=True, type=str)
    parser.add_argument(
        '--dataset', default='university1652', type=str,
        choices=['university1652', 'sues200'],
    )
    parser.add_argument(
        '--split', default=None, type=str,
        help='Override default test split for the selected dataset.',
    )
    parser.add_argument(
        '--sues_heights', default=[150, 200, 250, 300], type=int, nargs='+',
        help='SUES-200 drone altitudes to include (default: all four).',
    )
    parser.add_argument('--batch_size', default=32, type=int)
    parser.add_argument('--num_workers', default=8, type=int)
    parser.add_argument('--amp', action='store_true', default=True)
    args = parser.parse_args()

    metrics = run_eval(args)

    print('\n=== Stage 1 Retrieval (TTA hflip) ===')
    print(f"{'':>6} {'D->S':>8} {'S->D':>8}")
    for k in ('r@1', 'r@5', 'r@10', 'r@1%', 'ap'):
        d_key = f'd2s_{k}'
        s_key = f's2d_{k}'
        if d_key in metrics or s_key in metrics:
            d_val = metrics.get(d_key, float('nan'))
            s_val = metrics.get(s_key, float('nan'))
            label = ('AP' if k == 'ap' else k.upper())
            print(f"  {label:>4}: {d_val*100:7.2f}% {s_val*100:7.2f}%")
    print(
        f"  D->S gallery: {int(metrics.get('gallery_size', 0))}, "
        f"queries: {int(metrics.get('query_count', 0))}"
    )
    print(
        f"  S->D gallery: {int(metrics.get('s2d_gallery_size', 0))}, "
        f"queries: {int(metrics.get('s2d_query_count', 0))}"
    )
    if 'val_pos_sim' in metrics:
        print(f"  pos_sim:  {metrics['val_pos_sim']:.4f}")
    if 'val_neg_sim' in metrics:
        print(f"  neg_sim:  {metrics['val_neg_sim']:.4f}")
    if 'val_sim_gap' in metrics:
        print(f"  sim_gap:  {metrics['val_sim_gap']:.4f}")

    # Machine-parseable per-metric block for tools/log_crossarea_to_wandb.py.
    print('\n=== machine-readable ===')
    for k in sorted(metrics.keys()):
        v = metrics[k]
        if isinstance(v, float):
            print(f"  metric {k} = {v:.6f}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
