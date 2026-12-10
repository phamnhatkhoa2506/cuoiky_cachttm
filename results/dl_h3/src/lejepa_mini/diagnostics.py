"""Isotropy and Gaussianity diagnostics for a set of embeddings X (n, d).

* Second-order (isotropy): covariance spectrum, effective rank, participation ratio,
  per-dimension scale.
* Higher-order (Gaussianity beyond isotropy): on random unit directions, the unbiased
  Epps-Pulley distance to N(0,1), skewness and excess kurtosis -- computed both on the raw
  embeddings (what SIGReg targets) and after ZCA whitening (removes all second-order
  information, so whatever remains is non-Gaussianity proper).
"""
from __future__ import annotations

import torch

from .sigreg import EppsPulley, make_directions


@torch.no_grad()
def spectrum(x: torch.Tensor) -> dict:
    x = x.double()
    xc = x - x.mean(0, keepdim=True)
    cov = xc.T @ xc / (x.size(0) - 1)
    ev = torch.linalg.eigvalsh(cov).flip(0).clamp(min=0)
    p = ev / ev.sum()
    nz = p[p > 0]
    return {
        "dim": x.size(1),
        "total_var": ev.sum().item(),
        "mean_var": ev.mean().item(),
        "eff_rank": torch.exp(-(nz * nz.log()).sum()).item(),
        "participation_ratio": (ev.sum() ** 2 / (ev ** 2).sum()).item(),
        "top1_frac": p[0].item(),
        "cond_top_over_median": (ev[0] / ev.median().clamp(min=1e-12)).item(),
        "eigvals": ev.float().tolist(),
    }


@torch.no_grad()
def whiten(x: torch.Tensor, eps: float = 1e-5, ref: torch.Tensor | None = None) -> torch.Tensor:
    """ZCA-whiten x using mean/cov of ``ref`` (default: x itself)."""
    ref = x if ref is None else ref
    ref = ref.double()
    mu = ref.mean(0, keepdim=True)
    rc = ref - mu
    cov = rc.T @ rc / (ref.size(0) - 1)
    ev, U = torch.linalg.eigh(cov)
    w = U @ torch.diag((ev.clamp(min=0) + eps * ev.max()).rsqrt()) @ U.T
    return ((x.double() - mu) @ w).float()


@torch.no_grad()
def directional_gaussianity(x: torch.Tensor, num_dirs: int = 1024, seed: int = 12345,
                            chunk: int = 128) -> dict:
    """Stats of 1-D projections <a, x> over random unit directions a."""
    x = x.float()
    a = make_directions(x.size(1), num_dirs, seed, x.device)
    ep = EppsPulley(estimator="U").to(x.device)
    eps, skews, kurts, stds = [], [], [], []
    for i in range(0, num_dirs, chunk):
        p = x @ a[:, i:i + chunk]  # (n, c)
        eps.append(ep.distance(p))
        m, s = p.mean(0), p.std(0).clamp(min=1e-8)
        z = (p - m) / s
        skews.append(z.pow(3).mean(0))
        kurts.append(z.pow(4).mean(0) - 3.0)
        stds.append(s)
    ep_d, sk, ku, sd = (torch.cat(v) for v in (eps, skews, kurts, stds))

    def q(v):
        return {"mean": v.mean().item(), "median": v.median().item(), "p95": v.quantile(0.95).item()}

    return {"ep_dist": q(ep_d), "abs_skew": q(sk.abs()), "excess_kurt": q(ku), "abs_excess_kurt": q(ku.abs()),
            "proj_std": q(sd)}


@torch.no_grad()
def summarize(x: torch.Tensor, num_dirs: int = 1024, include_eigvals: bool = True) -> dict:
    sp = spectrum(x)
    if not include_eigvals:
        sp.pop("eigvals")
    return {
        "spectrum": sp,
        "mean_norm": x.float().norm(dim=1).mean().item(),
        "mean_abs_mean": x.float().mean(0).abs().mean().item(),
        "gauss_raw": directional_gaussianity(x, num_dirs),
        "gauss_white": directional_gaussianity(whiten(x), num_dirs),
    }
