"""Frozen-feature probes: linear (multinomial logistic), kNN (cosine / Euclidean), kernel (Nadaraya-Watson).

All functions take torch tensors and run on whatever device the tensors live on.
Hyper-parameters are selected on a held-out validation split of the *training* features;
the test set is only used for the final number.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _standardize(xtr: torch.Tensor, *others: torch.Tensor):
    mu, sd = xtr.mean(0, keepdim=True), xtr.std(0, keepdim=True).clamp(min=1e-6)
    return [(x - mu) / sd for x in (xtr, *others)]


def _fit_logreg(x, y, n_classes, wd, epochs=60, lr=1e-2, batch=1024, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    lin = torch.nn.Linear(x.size(1), n_classes).to(x.device)
    opt = torch.optim.AdamW(lin.parameters(), lr=lr, weight_decay=0.0)
    steps = epochs * math.ceil(x.size(0) / batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(epochs):
        perm = torch.randperm(x.size(0), generator=g).to(x.device)
        for i in range(0, x.size(0), batch):
            idx = perm[i:i + batch]
            loss = F.cross_entropy(lin(x[idx]), y[idx]) + 0.5 * wd * lin.weight.square().sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    return lin


@torch.no_grad()
def _acc(lin, x, y):
    return (lin(x).argmax(1) == y).float().mean().item()


def linear_probe(xtr, ytr, xte, yte, n_classes, val_idx=None, wd_grid=(0.0, 1e-5, 1e-4, 1e-3, 1e-2),
                 standardize=True, epochs=60):
    """Logistic-regression probe. wd selected on ``val_idx`` (indices into xtr), then refit on all of xtr."""
    xtr, xte = xtr.float(), xte.float()
    if standardize:
        xtr, xte = _standardize(xtr, xte)
    out = {"standardize": standardize}
    if val_idx is not None and len(wd_grid) > 1:
        mask = torch.ones(xtr.size(0), dtype=torch.bool, device=xtr.device)
        mask[val_idx.to(xtr.device)] = False
        val_accs = {}
        for wd in wd_grid:
            with torch.enable_grad():
                lin = _fit_logreg(xtr[mask], ytr[mask], n_classes, wd, epochs=epochs)
            val_accs[wd] = _acc(lin, xtr[~mask], ytr[~mask])
        best = max(val_accs, key=val_accs.get)
        out["val_acc_by_wd"] = {str(k): v for k, v in val_accs.items()}
    else:
        best = wd_grid[0]
    with torch.enable_grad():
        lin = _fit_logreg(xtr, ytr, n_classes, best, epochs=epochs)
    out.update(best_wd=best, train_acc=_acc(lin, xtr, ytr), test_acc=_acc(lin, xte, yte))
    return out


@torch.no_grad()
def _neighbors(xtr, xq, k, metric, chunk=2048):
    if metric == "cosine":
        xtr_n = F.normalize(xtr, dim=1)
    sims, idxs = [], []
    for i in range(0, xq.size(0), chunk):
        q = xq[i:i + chunk]
        if metric == "cosine":
            s = F.normalize(q, dim=1) @ xtr_n.T
        else:  # negative squared Euclidean distance
            s = -(q.square().sum(1, keepdim=True) - 2 * q @ xtr.T + xtr.square().sum(1)[None])
        v, j = s.topk(k, dim=1)
        sims.append(v)
        idxs.append(j)
    return torch.cat(sims), torch.cat(idxs)


@torch.no_grad()
def knn_probe(xtr, ytr, xte, yte, n_classes, k=20, metric="cosine", temperature=0.07):
    """kNN classifier. cosine: DINO-style exp(sim/T) weighted vote; euclidean: majority vote."""
    xtr, xte = xtr.float(), xte.float()
    sim, idx = _neighbors(xtr, xte, k, metric)
    labels = ytr[idx]  # (n_test, k)
    w = torch.exp(sim / temperature) if metric == "cosine" else torch.ones_like(sim)
    votes = torch.zeros(xte.size(0), n_classes, device=xte.device).scatter_add_(1, labels, w)
    return {"k": k, "metric": metric, "test_acc": (votes.argmax(1) == yte).float().mean().item()}


@torch.no_grad()
def kernel_probe(xtr, ytr, xte, yte, n_classes, val_idx, k_max=200, bw_grid=(0.25, 0.5, 1.0, 2.0)):
    """Nadaraya-Watson classifier with Gaussian kernel (truncated to k_max neighbours).
    Bandwidth h = c * median neighbour distance, c chosen on the validation split."""
    xtr, xte = xtr.float(), xte.float()
    mask = torch.ones(xtr.size(0), dtype=torch.bool, device=xtr.device)
    mask[val_idx.to(xtr.device)] = False

    def predict(xa, ya, xq, h):
        negd2, idx = _neighbors(xa, xq, k_max, "euclidean")
        w = torch.softmax(negd2 / (2 * h * h), dim=1)
        return torch.zeros(xq.size(0), n_classes, device=xq.device).scatter_add_(1, ya[idx], w).argmax(1)

    negd2, _ = _neighbors(xtr[mask], xtr[~mask], k_max, "euclidean")
    med = (-negd2).clamp(min=0).sqrt().median().item()
    accs = {c: (predict(xtr[mask], ytr[mask], xtr[~mask], c * med) == ytr[~mask]).float().mean().item()
            for c in bw_grid}
    best = max(accs, key=accs.get)
    acc = (predict(xtr, ytr, xte, best * med) == yte).float().mean().item()
    return {"bw_factor": best, "median_dist": med, "test_acc": acc}


def full_eval(feats: dict, ytr, yte, n_classes, val_idx, keys=("backbone", "proj")):
    """feats: {'backbone': (xtr, xte), 'proj': (xtr, xte)} -> nested dict of probe results."""
    res = {}
    for key in keys:
        xtr, xte = feats[key]
        res[key] = {
            "linear_std": linear_probe(xtr, ytr, xte, yte, n_classes, val_idx, standardize=True),
            "linear_raw": linear_probe(xtr, ytr, xte, yte, n_classes, val_idx, standardize=False),
            "knn_cos": knn_probe(xtr, ytr, xte, yte, n_classes, 20, "cosine"),
            "knn_l2": knn_probe(xtr, ytr, xte, yte, n_classes, 20, "euclidean"),
            "kernel": kernel_probe(xtr, ytr, xte, yte, n_classes, val_idx),
        }
    return res
