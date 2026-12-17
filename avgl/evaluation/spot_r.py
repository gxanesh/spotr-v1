"""SPOT-R: Spatial Partial-Optimal-Transport Re-ranking (design docs/spot_r_design.md).

Training-free geometric re-ranking of a shortlist. Given the frozen post-LBW token
maps of a query and a candidate, match them with unbalanced entropic optimal
transport, fit a closed-form weighted-Procrustes similarity transform to the plan,
and score by the geometrically-consistent transport mass (a soft dense inlier ratio).

All functions are batched over pairs (leading dim B). Tokens are L2-normalized unit
vectors on the sphere; grid positions are the fixed 14x14 cell centers in [-1,1]^2,
shared by query and candidate. No parameters, no training.
"""
from __future__ import annotations

import torch


def make_grid(g: int = 14, device=None, dtype=torch.float32) -> torch.Tensor:
    """Fixed [g*g, 2] cell-center positions in [-1, 1]^2 (row-major, matches a
    flattened [.., H, W] token map)."""
    ax = torch.linspace(-1 + 1.0 / g, 1 - 1.0 / g, g, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(ax, ax, indexing="ij")
    return torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=1)  # [g*g, 2] (x, y)


def sinkhorn_unbalanced(C: torch.Tensor, eps: float = 0.05, rho: float = 0.5,
                        iters: int = 30) -> torch.Tensor:
    """Log-domain unbalanced entropic OT (KL marginal penalties, uniform marginals).

    Args:
        C: [B, N, M] transport cost.
        eps: entropic regularization.
        rho: marginal KL weight (rho -> inf recovers balanced OT).
        iters: Sinkhorn iterations.
    Returns:
        pi: [B, N, M] transport plan (soft, sub-probability under partial matching).
    """
    B, N, M = C.shape
    dev, dt = C.device, C.dtype
    lam = rho / (rho + eps)                       # marginal-enforcement damping (<1 => partial)
    log_a = torch.full((B, N), -torch.log(torch.tensor(float(N))), device=dev, dtype=dt)
    log_b = torch.full((B, M), -torch.log(torch.tensor(float(M))), device=dev, dtype=dt)
    f = torch.zeros(B, N, device=dev, dtype=dt)
    g = torch.zeros(B, M, device=dev, dtype=dt)
    negC_eps = -C / eps
    for _ in range(iters):
        # S_ij = (f_i + g_j - C_ij)/eps
        S = negC_eps + (f.unsqueeze(2) + g.unsqueeze(1)) / eps
        log_r = torch.logsumexp(S, dim=2)         # [B, N] current row masses (log)
        f = f + lam * eps * (log_a - log_r)
        S = negC_eps + (f.unsqueeze(2) + g.unsqueeze(1)) / eps
        log_c = torch.logsumexp(S, dim=1)         # [B, M] current col masses (log)
        g = g + lam * eps * (log_b - log_c)
    S = negC_eps + (f.unsqueeze(2) + g.unsqueeze(1)) / eps
    return torch.exp(S)                            # [B, N, M]


def weighted_procrustes(pi: torch.Tensor, P: torch.Tensor, Q: torch.Tensor,
                        s_clamp=(1.0 / 3, 3.0)):
    """Closed-form weighted similarity transform T(p)=sRp+t minimizing
    sum_ij pi_ij ||s R P_i + t - Q_j||^2 (weighted Umeyama, batched, 2D).

    Args:
        pi: [B, N, M] weights (transport plan).
        P:  [N, 2] source grid positions (query).
        Q:  [M, 2] target grid positions (candidate).
    Returns:
        s [B], R [B,2,2], t [B,2].  R absorbs in-plane rotation (yaw-invariant).
    """
    B = pi.shape[0]
    dev, dt = pi.device, pi.dtype
    P = P.to(dev, dt); Q = Q.to(dev, dt)
    m = pi.sum(dim=(1, 2)).clamp_min(1e-8)                      # [B]
    wP = pi.sum(dim=2)                                          # [B, N] mass per source
    wQ = pi.sum(dim=1)                                          # [B, M] mass per target
    Pbar = (wP.unsqueeze(2) * P.unsqueeze(0)).sum(1) / m.unsqueeze(1)   # [B,2]
    Qbar = (wQ.unsqueeze(2) * Q.unsqueeze(0)).sum(1) / m.unsqueeze(1)   # [B,2]
    Pc = P.unsqueeze(0) - Pbar.unsqueeze(1)                     # [B,N,2]
    Qc = Q.unsqueeze(0) - Qbar.unsqueeze(1)                     # [B,M,2]
    # H = (1/m) sum_ij pi_ij (Qc_j)(Pc_i)^T   -> [B,2,2]
    H = torch.einsum('bnm,bmd,bne->bde', pi, Qc, Pc) / m.view(B, 1, 1)
    U, Sig, Vh = torch.linalg.svd(H)                           # H = U diag(Sig) Vh
    det = torch.det(U @ Vh)                                    # [B]
    D = torch.eye(2, device=dev, dtype=dt).unsqueeze(0).repeat(B, 1, 1)
    D[:, 1, 1] = det                                           # reflection fix
    R = U @ D @ Vh                                             # [B,2,2]
    var_p = (wP.unsqueeze(2) * Pc.pow(2).sum(-1, keepdim=True)).sum(1).squeeze(-1) / m  # [B]
    s = (Sig * torch.stack([torch.ones(B, device=dev, dtype=dt), det], 1)).sum(1) / var_p.clamp_min(1e-8)
    s = s.clamp(s_clamp[0], s_clamp[1])
    t = Qbar - s.view(B, 1) * torch.einsum('bde,be->bd', R, Pbar)
    return s, R, t


def spot_score(Xq: torch.Tensor, Yc: torch.Tensor, grid: torch.Tensor,
               eps=0.05, rho=0.5, sigma=0.15, iters=30, irls=1):
    """Geometrically-consistent transport-mass score S_geo for B query/candidate pairs.

    Args:
        Xq: [B, N, D] query tokens (L2-normalized).
        Yc: [B, M, D] candidate tokens (L2-normalized).
        grid: [N, 2] fixed cell positions (N == M).
    Returns:
        S_geo [B], and a dict of diagnostics (s, theta, mass, inlier_mass).
    """
    C = 1.0 - torch.bmm(Xq, Yc.transpose(1, 2))               # [B,N,M] cosine cost in [0,2]
    pi = sinkhorn_unbalanced(C, eps, rho, iters)
    sim = torch.bmm(Xq, Yc.transpose(1, 2))                   # [B,N,M]
    P = grid; Q = grid
    pi_w = pi
    for _ in range(irls + 1):
        s, R, t = weighted_procrustes(pi_w, P, Q)
        # residuals of transported source vs each target: ||sR P_i + t - Q_j||
        TP = s.view(-1, 1, 1) * torch.einsum('bde,ne->bnd', R, P) + t.unsqueeze(1)  # [B,N,2]
        r2 = (TP.unsqueeze(2) - Q.view(1, 1, -1, 2)).pow(2).sum(-1)                 # [B,N,M]
        gate = torch.exp(-r2 / (2 * sigma * sigma))                                # [B,N,M]
        pi_w = pi * gate                                                            # IRLS reweight
    mass = pi.sum(dim=(1, 2)).clamp_min(1e-8)
    inlier_mass = (pi * gate).sum(dim=(1, 2))
    S_geo = (pi * sim * gate).sum(dim=(1, 2)) / mass
    theta = torch.atan2(R[:, 1, 0], R[:, 0, 0])
    diag = {"s": s, "theta": theta, "mass": mass, "inlier_mass": inlier_mass}
    return S_geo, diag
