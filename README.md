# SPOT-R

**S**patial **P**artial-**O**ptimal-**T**ransport **R**e-ranking — a **training-free** Stage-2
verifier for UAV→satellite cross-view geo-localization.

SPOT-R re-ranks a Stage-1 retriever's Top-K shortlist by matching the two images' dense
spatial tokens with unbalanced entropic optimal transport, fitting a closed-form weighted
similarity transform to the transport plan, and scoring by the geometrically-consistent
transport mass (a soft dense inlier ratio). It has **no learned parameters and needs no
training** — it attaches to a frozen Stage-1 backbone and reuses its pre-pooling tokens.

> This repository is the **paper companion release**: the SPOT-R verifier plus exactly the
> Stage-1 model needed to reproduce the paper's main result — a **DINOv2-L full-fine-tune**
> retriever re-ranked by SPOT-R, in-domain (University-1652) and zero-shot cross-domain
> (University-1652 → SUES-200).

```
Stage-1 retrieval (DINOv2-L descriptor)  ->  Top-K
                                              |
                     dense token similarity  ->  Sinkhorn OT  ->  weighted Procrustes
                                              |         (+ IRLS geometric gating)
                     verification score  ->  fuse z(cos)+gamma*z(S_geo)  ->  rerank Top-K
                                              |
                     full ranking = [reranked Top-K] + [untouched tail]
```

## Frozen SPOT-R configuration

`eps=0.05, rho=0.5, sigma=0.15, Sinkhorn iters=30, IRLS=1, fusion gamma=0.5, K=10` — a single
fixed configuration, no per-setting tuning and no target-domain labels. The algorithm itself
([`avgl/evaluation/spot_r.py`](avgl/evaluation/spot_r.py)) depends only on PyTorch.

## What's here

```
avgl/
  evaluation/spot_r.py     The SPOT-R algorithm (Sinkhorn OT + weighted Procrustes + IRLS).
  models/stage1/           Stage-1 model (LBW DINOv2-L + GeM + descriptor head) and loader.
  models/backbone/         DINOv2 (LBW) backbone + building blocks.
  datasets/                University-1652 and SUES-200 loaders + eval transforms.
tools/
  eval_stage1.py           Stage-1 retrieval metrics (R@{1,5,10} + AP), both datasets/directions.
  spot_crosscity.py        SPOT-R re-ranking over the Stage-1 Top-K shortlist (+ gamma sweep).
configs/
  dinov2L_fullft.yaml      Architecture/eval config for the released checkpoint.
```

## Install

```bash
conda create -n spotr python=3.10 -y
conda activate spotr
pip install -r requirements.txt
# (optional) make `avgl` importable from anywhere instead of using PYTHONPATH=.
pip install -e .
```

All commands below assume you run from the repo root; prefix with `PYTHONPATH=.` if you did
not `pip install -e .`.

## Datasets

Obtain the datasets from their official sources and note their roots:

- **University-1652** — https://github.com/layumi/University1652-Baseline/tree/master
- **SUES-200** — https://github.com/Reza-Zhu/SUES-200-Benchmark

```
University-1652/        # in-domain (drone↔satellite, 1652 buildings)
SUES-200/               # cross-domain transfer (drone altitudes 150/200/250/300 m)
```

Dataset roots are passed on the command line via `--data_dir` (see Evaluation below).

## Checkpoint (download separately)

The Stage-1 DINOv2-L full-FT checkpoint is large (~3.5 GB) and is **not stored in git**.
Download it and place it at `checkpoints/dinov2L_fullft.pt`:

> **Download:** `<<ADD CHECKPOINT DOWNLOAD LINK HERE>>`

```
spot-r-paper/
└── checkpoints/
    └── dinov2L_fullft.pt
```

The loader infers the architecture from the checkpoint keys, so no extra flags are needed.

## Evaluation

With `checkpoints/dinov2L_fullft.pt` in place, evaluate Stage-1 retrieval and SPOT-R re-ranking.

**1. Stage-1 retrieval metrics (R@{1,5,10} + AP):**

```bash
# In-domain (University-1652), Drone→Satellite
CUDA_VISIBLE_DEVICES=0 python tools/eval_stage1.py \
    --dataset university1652 \
    --checkpoint checkpoints/dinov2L_fullft.pt \
    --config     configs/dinov2L_fullft.yaml \
    --data_dir   /path/to/University-1652 --batch_size 64

# Cross-domain (U-1652 → SUES-200, zero-shot), Drone→Satellite
CUDA_VISIBLE_DEVICES=0 python tools/eval_stage1.py \
    --dataset sues200 \
    --checkpoint checkpoints/dinov2L_fullft.pt \
    --config     configs/dinov2L_fullft.yaml \
    --data_dir   /path/to/SUES-200 \
    --sues_heights 150 200 250 300 --batch_size 64
```

**2. SPOT-R re-ranking (ΔR@1 over the Top-K shortlist):**

```bash
# Cross-domain D→S (University-1652 -> SUES-200, zero-shot)
CUDA_VISIBLE_DEVICES=0 python tools/spot_crosscity.py \
    --dataset sues200 --direction d2s \
    --ckpt   checkpoints/dinov2L_fullft.pt \
    --config configs/dinov2L_fullft.yaml \
    --heights 150 200 250 300

# In-domain D→S
CUDA_VISIBLE_DEVICES=0 python tools/spot_crosscity.py \
    --dataset university1652 --direction d2s \
    --ckpt   checkpoints/dinov2L_fullft.pt \
    --config configs/dinov2L_fullft.yaml
```

`spot_crosscity.py` reports Stage-1 vs +SPOT-R R@1 and a `gamma` sweep around the frozen
`gamma=0.5`; the Stage-1 evaluator in step 1 reports AP. Pass `--direction s2d` for the
Satellite→Drone direction.

## License

The SPOT-R code is released under the **MIT License** (see [`LICENSE`](LICENSE)). The Stage-1
model builds on DINOv2 (Meta AI) and the datasets keep their own terms; obtain them from their
upstream sources and comply with their licenses.
