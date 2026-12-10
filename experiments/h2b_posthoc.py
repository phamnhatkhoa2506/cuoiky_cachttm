"""H2b post-hoc (CPU): change the *Gaussianity* of learned features while keeping their covariance fixed,
then measure linear vs kNN probes.

Pipeline (all maps fitted on train features only, then applied to test):
    x  --center, ZCA-whiten-->  w  --T-->  v  --re-whiten-->  v'  --multiply by Sigma^{1/2}-->  x'
so cov_train(x') = cov_train(x) exactly; only the higher-order shape (and nonlinear geometry) changes. Every T used
here is a bijection, so no label information is lost -- only how accessible it is to simple probes.

    orig        x' = x
    pow<p>      de-Gaussianize: v = sign(Rw) |Rw|^p, R a random rotation (spreads the non-Gaussianity over all
                directions). p > 1 -> heavy tails (leptokurtic), p < 1 -> light tails / bimodal (platykurtic)
    rbig<K>     Gaussianize: K iterations of RBIG (random rotation + rank-based marginal Gaussianization),
                re-whitening after every iteration

Prediction (notes/02, H2b): linear probe ~unchanged, kNN tracks Gaussianity. Causal check: does Gaussianizing 2M
features close the kNN gap to EP, and does de-Gaussianizing EP features open one?

    python experiments/h2b_posthoc.py --features results/.../features.npz --tag ep_s0 [--keys z h]
    python experiments/h2b_posthoc.py --plot
Output: results/posthoc/h2b_<tag>.json, figures/h2b.pdf
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from lejepa_mini.diagnostics import directional_gaussianity, spectrum, whiten  # noqa: E402
from lejepa_mini.evaluate import knn_probe, linear_probe  # noqa: E402

OUT = os.path.join(ROOT, "results", "posthoc")
FIG = os.path.join(ROOT, "figures")
TRANSFORMS = ("orig", "pow0.5", "pow1.5", "pow2", "pow3", "rbig1", "rbig3", "rbig10")


def _eig(x, eps=1e-5):
    cov = np.cov(x, rowvar=False)
    ev, U = np.linalg.eigh(cov)
    ev = np.clip(ev, 0, None) + eps * ev.max()
    return ev, U


class Whitener:
    def __init__(self, x_tr):
        self.mu = x_tr.mean(0)
        self.ev, self.U = _eig(x_tr - self.mu)

    def fwd(self, x):
        return ((x - self.mu) @ self.U) / np.sqrt(self.ev) @ self.U.T

    def inv(self, w):
        return (w @ self.U) * np.sqrt(self.ev) @ self.U.T + self.mu


def rotation(d, seed):
    q, r = np.linalg.qr(np.random.default_rng(seed).standard_normal((d, d)))
    return q * np.sign(np.diag(r))


def marginal_gaussianize(u_tr, u_te):
    from scipy.special import ndtri
    n = len(u_tr)
    grid = (np.arange(n) + 0.5) / n
    out_tr, out_te = np.empty_like(u_tr), np.empty_like(u_te)
    for j in range(u_tr.shape[1]):
        s = np.sort(u_tr[:, j])
        out_tr[:, j] = ndtri(np.interp(u_tr[:, j], s, grid))
        out_te[:, j] = ndtri(np.interp(u_te[:, j], s, grid))
    return out_tr, out_te


def transform(x_tr, x_te, name, seed=0):
    if name == "orig":
        return x_tr, x_te
    W = Whitener(x_tr)
    w_tr, w_te = W.fwd(x_tr), W.fwd(x_te)
    d = x_tr.shape[1]
    if name.startswith("pow"):
        p = float(name[3:])
        R = rotation(d, seed)
        v_tr, v_te = (np.sign(u) * np.abs(u) ** p for u in (w_tr @ R, w_te @ R))
        W2 = Whitener(v_tr)
        w_tr, w_te = W2.fwd(v_tr) @ R.T, W2.fwd(v_te) @ R.T
    elif name.startswith("rbig"):
        for k in range(int(name[4:])):
            R = rotation(d, seed + 1000 + k)
            v_tr, v_te = marginal_gaussianize(w_tr @ R, w_te @ R)
            W2 = Whitener(v_tr)
            w_tr, w_te = W2.fwd(v_tr), W2.fwd(v_te)
    else:
        raise ValueError(name)
    return W.inv(w_tr), W.inv(w_te)


def evaluate(x_tr, x_te, y_tr, y_te, n_classes):
    xt, xe = torch.from_numpy(x_tr).float(), torch.from_numpy(x_te).float()
    yt, ye = torch.from_numpy(y_tr), torch.from_numpy(y_te)
    g = directional_gaussianity(whiten(xt), num_dirs=512)
    return {
        "linear": linear_probe(xt, yt, xe, ye, n_classes, val_idx=None, wd_grid=(1e-4,))["test_acc"],
        "knn_cos": knn_probe(xt, yt, xe, ye, n_classes, k=20, metric="cosine")["test_acc"],
        "knn_l2": knn_probe(xt, yt, xe, ye, n_classes, k=20, metric="euclidean")["test_acc"],
        "ep_white": g["ep_dist"]["mean"],
        "kurt_white": g["abs_excess_kurt"]["mean"],
        "eff_rank": spectrum(xt)["eff_rank"],
    }


def run(a):
    torch.manual_seed(0)
    d = np.load(a.features)
    y_tr, y_te = d["y_tr"], d["y_te"]
    n_classes = int(y_tr.max()) + 1
    out_path = os.path.join(OUT, f"h2b_{a.tag}.json")
    res = json.load(open(out_path)) if os.path.exists(out_path) else {"tag": a.tag, "rows": []}
    res["features_path"] = os.path.relpath(a.features, ROOT)
    done = {(r["key"], r["transform"]) for r in res["rows"]}
    for key in a.keys:
        x_tr, x_te = d[f"{key}_tr"].astype(np.float64), d[f"{key}_te"].astype(np.float64)
        for name in a.transforms:
            if (key, name) in done:
                continue
            t0 = time.time()
            xt, xe = transform(x_tr, x_te, name)
            row = {"key": key, "transform": name, **evaluate(xt, xe, y_tr, y_te, n_classes)}
            row["sec"] = round(time.time() - t0, 1)
            res["rows"].append(row)
            print(f"{a.tag} {key} {name:7s} lin {row['linear']:.4f} knn_cos {row['knn_cos']:.4f} "
                  f"knn_l2 {row['knn_l2']:.4f} ep_w {row['ep_white']:.5f} |kurt|_w {row['kurt_white']:.3f} "
                  f"erank {row['eff_rank']:.1f} ({row['sec']}s)", flush=True)
            os.makedirs(OUT, exist_ok=True)
            json.dump(res, open(out_path, "w"), indent=1)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "figure.dpi": 150,
                         "axes.spines.top": False, "axes.spines.right": False})
    files = sorted(glob.glob(os.path.join(OUT, "h2b_*.json")))
    rows = [dict(r, method=json.load(open(f))["tag"].split("_")[0]) for f in files for r in json.load(open(f))["rows"]]
    keys = [k for k in ("z", "h") if any(r["key"] == k for r in rows)]
    col = {"ep": "#2e86ab", "2m": "#d1495b"}
    probes = (("linear", "linear"), ("knn_cos", "kNN cos"), ("knn_l2", "kNN L2"))
    fig, axs = plt.subplots(len(keys), 3, figsize=(6.8, 2.2 * len(keys)), squeeze=False)
    for i, key in enumerate(keys):
        for j, (pk, pl) in enumerate(probes):
            ax = axs[i, j]
            for meth in ("ep", "2m"):
                for tr in TRANSFORMS:
                    pts = [r for r in rows if r["key"] == key and r["method"] == meth and r["transform"] == tr]
                    if not pts:
                        continue
                    x = np.mean([np.log10(r["ep_white"]) for r in pts])
                    y = np.array([r[pk] * 100 for r in pts])
                    mk = "o" if tr == "orig" else ("^" if tr.startswith("pow") else "s")
                    ax.errorbar(x, y.mean(), yerr=y.std(ddof=1) if len(y) > 1 else 0, fmt=mk, ms=4,
                                color=col[meth], mfc=col[meth] if tr == "orig" else "white", capsize=1.5)
                    if j == 0 and meth == "ep":
                        ax.annotate(tr, (x, y.mean()), fontsize=5.5, xytext=(2, 2), textcoords="offset points")
            ax.set_title(f"{'projector z' if key == 'z' else 'backbone h'}: {pl}")
            ax.set_xlabel(r"$\log_{10}$ EP distance (whitened)")
            if j == 0:
                ax.set_ylabel("test acc. (%)")
    axs[0, 0].plot([], [], "o", color=col["ep"], label="EP")
    axs[0, 0].plot([], [], "o", color=col["2m"], label="2M")
    axs[0, 0].plot([], [], "^", color="k", mfc="white", label="pow (de-Gauss.)")
    axs[0, 0].plot([], [], "s", color="k", mfc="white", label="RBIG (Gauss.)")
    axs[0, 0].legend(frameon=False, loc="lower left")
    fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, "h2b.pdf"), bbox_inches="tight")
    print("wrote", os.path.join(FIG, "h2b.pdf"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features")
    p.add_argument("--tag")
    p.add_argument("--keys", nargs="+", default=["z", "h"])
    p.add_argument("--transforms", nargs="+", default=list(TRANSFORMS))
    p.add_argument("--plot", action="store_true")
    a = p.parse_args()
    if a.plot:
        plot()
    else:
        run(a)


if __name__ == "__main__":
    main()
