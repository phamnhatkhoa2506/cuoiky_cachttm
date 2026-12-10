"""Figures for the CPU synthetic experiments (H1, H3).

Inputs  results/synthetic/{h1,h3_A,h3_B,h3_C}.json (missing files are skipped)
Outputs figures/h1_synthetic.pdf, figures/h3_theory.pdf, figures/h3_toy.pdf
    python experiments/plot_synthetic.py
"""
from __future__ import annotations

import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results", "synthetic")
FIG = os.path.join(ROOT, "figures")

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "figure.dpi": 150,
                     "axes.spines.top": False, "axes.spines.right": False})
C_N = {32: "#d1495b", 128: "#2e86ab", 512: "#3d3d3d"}
C_EST = {"V": "#d1495b", "U": "#2e86ab"}


def _load(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


def fig_h1():
    r = _load("h1.json")
    if r is None:
        return
    rows = r["results"]
    titles = {"iso": r"isotropic task prior", "top": r"signal on high-variance axes",
              "bottom": r"signal on low-variance axes"}
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.0), sharey=False)
    for ax, task in zip(axes, ("iso", "top", "bottom")):
        for n in (32, 128, 512):
            sel = sorted((x for x in rows if x["task"] == task and x["n"] == n), key=lambda x: x["gamma"])
            g = [x["gamma"] for x in sel]
            ax.plot(g, [x["risk_min"] for x in sel], "-o", ms=3, color=C_N[n], label=f"n={n}, tuned ridge")
            ax.plot(g, [x["risk_lam0"] for x in sel], "--", color=C_N[n], lw=1, alpha=0.8,
                    label=f"n={n}, ridge$\\to$0")
        ax.set_yscale("log")
        ax.set_title(titles[task])
        ax.set_xlabel(r"anisotropy $\gamma$  ($\ell_k\propto k^{-\gamma}$)")
    axes[0].set_ylabel("excess risk")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "h1_synthetic.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("wrote h1_synthetic.pdf")


def fig_h3_theory():
    r = _load("h3_A.json")
    if r is None:
        return
    n = np.array(r["n"], float)
    fig, ax = plt.subplots(figsize=(2.6, 2.0))
    nn = np.logspace(np.log10(n.min()) - 0.1, np.log10(n.max()) + 0.1, 100)
    ax.plot(nn, 1 / nn, "k-", lw=1, label=r"Prop. 3: $1/n$")
    ax.plot(n, 1 - np.array(r["exact_integral"]), "o", ms=5, mfc="none", color=C_EST["U"], label="exact integral")
    ax.plot(n, 1 - np.array(r["official_quadrature"]), "x", ms=4, color=C_EST["V"],
            label="official quadrature")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("sample size $n$")
    ax.set_ylabel(r"$1 - s^\star$")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "h3_theory.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("wrote h3_theory.pdf")


def _agg(rows, key):
    d = defaultdict(list)
    for x in rows:
        d[key(x)].append(x["std_mean"])
    return {k: (np.mean(v), np.std(v)) for k, v in d.items()}


def fig_h3_toy():
    rb, rc = _load("h3_B.json"), _load("h3_C.json")
    if rb is None and rc is None:
        return
    panels = [p for p in (rb, rc) if p is not None]
    fig, axes = plt.subplots(1, len(panels), figsize=(2.9 * len(panels), 2.1), squeeze=False)
    axes = axes[0]
    k = 0
    if rb is not None:
        ax = axes[k]; k += 1
        a = _agg(rb, lambda x: (x["est"], x["n"]))
        ns = sorted({x["n"] for x in rb})
        for est in ("V", "U"):
            m = np.array([a[(est, n)][0] for n in ns]); s = np.array([a[(est, n)][1] for n in ns])
            ax.errorbar(ns, m, s, fmt="-o", ms=3, color=C_EST[est], capsize=2, label=f"{est}-statistic")
        nn = np.array(ns, float)
        ax.plot(nn, 1 - 1 / nn, "k:", lw=1, label="$1-1/n$")
        ax.axhline(1, color="gray", lw=0.6)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("SIGReg sample size $n$")
        ax.set_ylabel("embedding std (per direction)")
        ax.set_title(r"pure SIGReg ($\lambda=1$)")
        ax.legend(frameon=False)
    if rc is not None:
        ax = axes[k]
        a = _agg(rc, lambda x: (x["est"], x["lamb"], x["n"]))
        ns = sorted({x["n"] for x in rc})
        lambs = sorted({x["lamb"] for x in rc})
        styles = dict(zip(lambs, ("-", "--", ":")))
        for est in ("V", "U"):
            for lb in lambs:
                m = [a[(est, lb, n)][0] for n in ns]
                ax.plot(ns, m, styles[lb], marker="o", ms=3, color=C_EST[est], label=f"{est}, $\\lambda$={lb}")
        ax.axhline(1, color="gray", lw=0.6)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("SIGReg sample size $n$")
        ax.set_title(r"toy LeJEPA (invariance + SIGReg)")
        ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "h3_toy.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("wrote h3_toy.pdf")


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    fig_h1()
    fig_h3_theory()
    fig_h3_toy()
