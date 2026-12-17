#!/usr/bin/env python3
"""SPOT-R cross-city zero-shot validation + honest gamma-transfer check.

Apply the U-1652-trained v3 model ZERO-SHOT to SUES-200 (63.9%-ish baseline, large
convertible band), then SPOT-R re-rank. Reports the result at the U-1652-FROZEN
gamma=0.5 (does the fusion weight transfer across datasets? — the validation the
memorized train split couldn't provide) plus a full sweep for context.
"""
from __future__ import annotations
import argparse, importlib.util, sys, os
from pathlib import Path
import torch, torch.nn.functional as F
from torch.amp import autocast
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
import yaml

_TD = Path(__file__).parent
sys.path.insert(0, str(_TD.parent))
_s1 = importlib.util.spec_from_file_location("e1", str(_TD / "eval_stage1.py"))
_e1 = importlib.util.module_from_spec(_s1); _s1.loader.exec_module(_e1)
from avgl.datasets import SUES200Dataset, University1652Dataset
from avgl.datasets.transforms import build_transforms
from avgl.evaluation.spot_r import make_grid, spot_score

CKPT = "checkpoints/dinov2L_fullft.pt"   # default: DINOv2-L full-FT U-1652 model (zero-shot on SUES). See README for download.


@torch.no_grad()
def extract(model, ds, device, bs=64):
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=8, pin_memory=True)
    qd, rd, qt, rt, lb = [], [], [], [], []
    for batch in tqdm(loader, desc='extract'):
        x = batch['query'].to(device, non_blocking=True)
        y = batch['reference'].to(device, non_blocking=True)
        lb.append(batch['label'])
        with autocast('cuda'):
            qo = model.encode(x, viewpoint='drone', return_features=True)
            qf = model.encode(torch.flip(x, [3]), viewpoint='drone')
            ro = model.encode(y, viewpoint='satellite', return_features=True)
            rf = model.encode(torch.flip(y, [3]), viewpoint='satellite')
        qd.append(F.normalize(qo['descriptor'] + qf['descriptor'], dim=-1).cpu())
        rd.append(F.normalize(ro['descriptor'] + rf['descriptor'], dim=-1).cpu())
        for feats, store in [(qo['features'], qt), (ro['features'], rt)]:
            f = F.avg_pool2d(feats.float(), 2); B, C, H, W = f.shape
            store.append(F.normalize(f.reshape(B, C, H * W).transpose(1, 2), dim=-1).half().cpu())
    return (torch.cat(qd), torch.cat(rd), torch.cat(qt), torch.cat(rt), torch.cat(lb))


def zscore(x): return (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/dinov2L_fullft.yaml')
    ap.add_argument('--cache', default=None)
    ap.add_argument('--eps', default=0.05, type=float); ap.add_argument('--rho', default=0.5, type=float)
    ap.add_argument('--sigma', default=0.15, type=float); ap.add_argument('--chunk', default=384, type=int)
    ap.add_argument('--gamma_frozen', default=0.5, type=float)
    ap.add_argument('--ckpt', default=CKPT, help='checkpoint (default U-1652 v3; pass SUES ckpt for in-domain)')
    ap.add_argument('--heights', nargs='+', type=int, default=[150, 200, 250, 300], help='SUES drone altitudes')
    ap.add_argument('--direction', default='d2s', choices=['d2s', 's2d'])
    ap.add_argument('--dataset', default='sues200', choices=['sues200', 'university1652'])
    ap.add_argument('--data_dir', default=None,
                    help='Dataset root. Falls back to $SPOTR_SUES_ROOT / $SPOTR_U1652_ROOT.')
    args = ap.parse_args()
    dev = 'cuda'

    if args.cache and Path(args.cache).exists():
        z = torch.load(args.cache, map_location='cpu')
        qd, rd, qt, rt, lb = z['qd'], z['rd'], z['qt'], z['rt'], z['lb']
        print("loaded cache")
    else:
        with open(args.config) as fy: cfg = yaml.safe_load(fy)
        model = _e1._detect_and_build_model(args.ckpt, dev); model.eval()
        vqt, vrt = build_transforms(cfg, split='val')
        if args.dataset == 'sues200':
            root = args.data_dir or os.environ.get('SPOTR_SUES_ROOT')
            if not root:
                raise SystemExit("Pass --data_dir /path/to/SUES-200 (or set SPOTR_SUES_ROOT).")
            ds = SUES200Dataset(root=root, split='test', heights=args.heights,
                                query_transform=vqt, reference_transform=vrt)
        else:
            root = args.data_dir or os.environ.get('SPOTR_U1652_ROOT')
            if not root:
                raise SystemExit("Pass --data_dir /path/to/University-1652 (or set SPOTR_U1652_ROOT).")
            ds = University1652Dataset(root=root, split='test',
                                       query_transform=vqt, reference_transform=vrt)
        print(f"{args.dataset} test: {len(ds)} samples")
        qd, rd, qt, rt, lb = extract(model, ds, dev)
        if args.cache: torch.save(dict(qd=qd, rd=rd, qt=qt, rt=rt, lb=lb), args.cache)

    lb = lb.long(); N = qd.shape[0]
    uniq = lb.unique(); C = uniq.numel()
    remap = {int(b): i for i, b in enumerate(uniq.tolist())}
    cidx = torch.tensor([remap[int(b)] for b in lb.tolist()])
    # dedup satellite gallery (one tile per location) + its tokens
    gal = torch.zeros(C, qd.shape[1]); gtok = torch.zeros(C, qt.shape[1], qt.shape[2], dtype=qt.dtype)
    seen = torch.zeros(C, dtype=torch.bool)
    for i in range(N):
        c = int(cidx[i])
        if not seen[c]: gal[c] = rd[i]; gtok[c] = rt[i]; seen[c] = True
    gal = F.normalize(gal, dim=1)

    # Direction: d2s = drone query -> sat gallery (single-pos); s2d = sat query -> drone gallery (multi-pos)
    if args.direction == 's2d':
        q_desc, q_tok, q_cls = gal, gtok, torch.arange(C)          # 80 sat queries
        g_desc, g_tok, g_cls = qd, qt, cidx                        # N drone gallery
    else:
        q_desc, q_tok, q_cls = qd, qt, cidx                        # N drone queries
        g_desc, g_tok, g_cls = gal, gtok, torch.arange(C)          # 80 sat gallery
    Nq = q_desc.shape[0]; Ngal = g_desc.shape[0]
    cos = q_desc @ g_desc.t()                                      # [Nq, Ngal]
    K = min(10, Ngal)
    top = cos.topk(K, 1).indices                                   # [Nq, K]
    is_true = (g_cls[top] == q_cls[:, None])                       # [Nq, K] multi-positive mask
    r1 = is_true[:, 0].float().mean().item()*100
    r10 = is_true.any(1).float().mean().item()*100
    print(f"\n=== SUES {args.direction} (ckpt={Path(args.ckpt).parent.name}) ===")
    print(f"baseline {args.direction}: R@1={r1:.2f}  R@{K}={r10:.2f}  Nq={Nq} gallery={Ngal}  H_{K}={r10-r1:.2f}pp")

    # SPOT-R over all queries' top-K
    grid = make_grid(14, device=dev); gd = g_tok.to(dev)
    pq = torch.arange(Nq * K) // K; ps = torch.arange(Nq * K) % K; shf = top.reshape(-1)
    Sfl = torch.zeros(Nq * K)
    for i in tqdm(range(0, Nq * K, args.chunk), desc='spot'):
        qi = pq[i:i+args.chunk]; cj = shf[i:i+args.chunk]
        sg, _ = spot_score(q_tok[qi].to(dev).float(), gd[cj].float(), grid,
                           eps=args.eps, rho=args.rho, sigma=args.sigma, iters=30, irls=1)
        Sfl[i:i+args.chunk] = sg.cpu()
    Sgeo = Sfl.reshape(Nq, K)
    cos_short = cos.gather(1, top)
    zk = zscore(cos_short); zg = zscore(Sgeo)
    print(f"\n=== SPOT-R re-rank (frozen gamma={args.gamma_frozen} from U-1652, + sweep) ===")
    for gam in [0.0, 0.2, 0.3, args.gamma_frozen, 0.7, 1.0, 1.5]:
        new1 = (zk + gam * zg).argmax(1)
        correct = is_true.gather(1, new1[:, None]).squeeze(1)
        rr1 = correct.float().mean().item()*100
        tag = '  <-- frozen' if gam == args.gamma_frozen else ''
        print(f"  gamma={gam:<4}  R@1={rr1:.2f}  ({rr1 - r1:+.3f} vs baseline){tag}")


if __name__ == '__main__':
    main()
