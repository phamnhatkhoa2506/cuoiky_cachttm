"""H1 post-hoc (CPU): re-shape the spectrum of *learned* features and measure linear-probe accuracy.

For features X (train mean removed) with PCA X = sum_k sqrt(l_k) u_k (.), the gamma-transform
    T_gamma(x) = U diag(l^{(gamma-1)/2}) U^T x,   rescaled so that mean variance per dim = 1
gives spectrum l_k^gamma (gamma=0: whitened / isotropic, gamma=1: original, gamma=2: exaggerated). All transforms are
invertible on the retained PCs, so they span the same linear functions (Prop. 1).

Probe: multi-output ridge regression on one-hot labels (ridge classifier) via SVD, for a whole lambda path at once.
    acc_lam0   : lambda -> 0 (min-norm when n < K)         -> should be gamma-invariant when n > K (Prop. 1)
    acc_loo    : lambda chosen by closed-form leave-one-out squared error (no test labels)
    acc_oracle : best lambda on the test set (ceiling; used only to show the prior effect, Prop. 2)
Few-shot: s labelled images per class, `draws` random draws; the transform is fitted on all (unlabelled) train data.

Label alignment: share of between-class scatter in the top-k PCs vs k/K (random), and the "alignment profile".

    python experiments/h1_posthoc.py --features results/runs/h2m_ep_s0/features.npz --tag ep_s0 [--key h]
Output: results/posthoc/h1_<tag>.json
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "posthoc")

GAMMAS = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0)
SHOTS = (1, 5, 10, 100, 0)  # 0 = all
ALPHAS = np.logspace(-8, 3, 34)  # lambda = alpha * n


def spectral_transform(x_tr, x_te, gamma, eig_floor=1e-6):
    mu = x_tr.mean(0)
    xc_tr, xc_te = x_tr - mu, x_te - mu
    cov = xc_tr.T @ xc_tr / len(xc_tr)
    l, U = np.linalg.eigh(cov)
    keep = l > eig_floor * l.max()
    l, U = l[keep], U[:, keep]
    scale = l ** ((gamma - 1) / 2)
    new_l = l ** gamma
    scale = scale / np.sqrt(new_l.mean())  # mean variance per retained dim = 1
    return (xc_tr @ U) * scale, (xc_te @ U) * scale, int(keep.sum())


def label_alignment(x_tr, y_tr, n_classes):
    """Share of between-class scatter captured by the top-k PCs (k = 1%, 5%, 10%, 25% of retained dims)."""
    mu = x_tr.mean(0)
    xc = x_tr - mu
    l, U = np.linalg.eigh(xc.T @ xc / len(xc))
    order = np.argsort(l)[::-1]
    l, U = l[order], U[:, order]
    keep = l > 1e-6 * l[0]
    l, U = l[keep], U[:, keep]
    means = np.stack([xc[y_tr == c].mean(0) for c in range(n_classes)])
    pri = np.bincount(y_tr, minlength=n_classes) / len(y_tr)
    proj = means @ U  # (C, r)
    between = (pri[:, None] * proj ** 2).sum(0)  # between-class variance along each PC
    cum = np.cumsum(between) / between.sum()
    r = len(l)
    out = {"rank": r}
    for frac in (0.01, 0.05, 0.1, 0.25):
        k = max(1, int(round(frac * r)))
        out[f"top{int(frac * 100)}pct"] = float(cum[k - 1])
    # Fisher ratio per PC, correlation of log ratio with log eigenvalue
    ratio = between / l
    out["spearman_eig_vs_fisher_ratio"] = float(_spearman(l, ratio))
    out["between_share_profile"] = cum[np.unique(np.geomspace(1, r, 20).astype(int)) - 1].tolist()
    return out


def _spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return np.corrcoef(ra, rb)[0, 1]


def ridge_path(x_tr, Y, x_te, y_te):
    """Accuracies along ALPHAS. Returns (acc_test[alpha], loo_mse[alpha]). Centered x; Y one-hot (centered)."""
    n = len(x_tr)
    ym = Y.mean(0)
    Yc = Y - ym
    U, s, Vt = np.linalg.svd(x_tr, full_matrices=False)
    tol = s.max() * max(x_tr.shape) * np.finfo(np.float64).eps
    nz = s > tol
    U, s, Vt = U[:, nz], s[nz], Vt[nz]
    UtY = U.T @ Yc  # (r, C)
    A = x_te @ Vt.T  # (m, r)
    U2 = U ** 2
    acc, loo = np.empty(len(ALPHAS)), np.empty(len(ALPHAS))
    for i, a in enumerate(ALPHAS):
        lam = a * n
        f = s / (s ** 2 + lam)
        pred = A @ (f[:, None] * UtY) + ym
        acc[i] = (pred.argmax(1) == y_te).mean()
        h = U2 @ (s ** 2 / (s ** 2 + lam))  # leverage (centering adds 1/n)
        h = h + 1.0 / n
        fit = U @ ((s ** 2 / (s ** 2 + lam))[:, None] * UtY) + ym
        res = (Y - fit) / np.clip(1 - h, 1e-8, None)[:, None]
        loo[i] = (res ** 2).mean()
    return acc, loo


def sample_shots(y, shot, n_classes, rng):
    if shot == 0:
        return np.arange(len(y))
    return np.concatenate([rng.choice(np.flatnonzero(y == c), shot, replace=False) for c in range(n_classes)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--key", default="h", help="h = backbone, z = projector")
    p.add_argument("--draws", type=int, default=10)
    p.add_argument("--max-test", type=int, default=10000)
    a = p.parse_args()
    os.makedirs(OUT, exist_ok=True)
    d = np.load(a.features)
    x_tr, x_te = d[f"{a.key}_tr"].astype(np.float64), d[f"{a.key}_te"].astype(np.float64)
    y_tr, y_te = d["y_tr"].astype(int), d["y_te"].astype(int)
    x_te, y_te = x_te[:a.max_test], y_te[:a.max_test]
    C = int(y_tr.max()) + 1
    try:
        fpath = os.path.relpath(a.features, ROOT)
    except ValueError:  # different drive on Windows
        fpath = os.path.abspath(a.features)
    res = {"tag": a.tag, "feature": a.key, "features_path": fpath, "gammas": GAMMAS,
           "shots": SHOTS, "alphas": ALPHAS.tolist(), "alignment": label_alignment(x_tr, y_tr, C), "rows": []}
    print(a.tag, "alignment:", {k: v for k, v in res["alignment"].items() if k != "between_share_profile"}, flush=True)
    t0 = time.time()
    for g in GAMMAS:
        f_tr, f_te, r = spectral_transform(x_tr, x_te, g)
        for shot in SHOTS:
            rng = np.random.default_rng(0)  # same draws for every gamma (paired comparison)
            for draw in range(1 if shot == 0 else a.draws):
                idx = sample_shots(y_tr, shot, C, rng)
                Y = np.eye(C)[y_tr[idx]]
                acc, loo = ridge_path(f_tr[idx], Y, f_te, y_te)
                res["rows"].append(dict(gamma=g, shot=shot, draw=draw, rank=r, acc_lam0=float(acc[0]),
                                        acc_loo=float(acc[np.argmin(loo)]), alpha_loo=float(ALPHAS[np.argmin(loo)]),
                                        acc_oracle=float(acc.max()), alpha_oracle=float(ALPHAS[acc.argmax()])))
            sel = [x for x in res["rows"] if x["gamma"] == g and x["shot"] == shot]
            print(f"  gamma={g:<4} shot={shot:<3} lam0={np.mean([x['acc_lam0'] for x in sel]):.4f} "
                  f"loo={np.mean([x['acc_loo'] for x in sel]):.4f} "
                  f"oracle={np.mean([x['acc_oracle'] for x in sel]):.4f}  ({time.time() - t0:.0f}s)", flush=True)
    with open(os.path.join(OUT, f"h1_{a.tag}.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
