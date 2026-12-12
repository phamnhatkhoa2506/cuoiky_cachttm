"""Compact figures for the LNCS report (text width 12.2 cm).

    python experiments/paper_figs.py   -> figures/h2b_proj.{pdf,png}

h2b_proj: projector-only version of figures/h2b.pdf (linear and kNN-cos panels), with labels only on the
transforms discussed in the text.
"""
import glob
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "posthoc")
FIG = os.path.join(ROOT, "figures")
TRANSFORMS = ("orig", "pow0.5", "pow1.5", "pow2", "pow3", "rbig1", "rbig3", "rbig10")
LABELED = {"orig": "original", "pow3": "pow3", "rbig10": "RBIG10"}


def h2b_proj():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False})
    files = sorted(glob.glob(os.path.join(OUT, "h2b_*.json")))
    rows = [dict(r, method=json.load(open(f))["tag"].split("_")[0]) for f in files for r in json.load(open(f))["rows"]]
    rows = [r for r in rows if r["key"] == "z"]
    col = {"ep": "#2e86ab", "2m": "#d1495b"}
    fig, axs = plt.subplots(1, 2, figsize=(4.8, 2.1))
    for ax, (pk, pl) in zip(axs, (("linear", "linear probe"), ("knn_cos", "kNN (cosine)"))):
        for meth in ("ep", "2m"):
            for tr in TRANSFORMS:
                pts = [r for r in rows if r["method"] == meth and r["transform"] == tr]
                if not pts:
                    continue
                x = np.mean([np.log10(r["ep_white"]) for r in pts])
                y = np.array([r[pk] * 100 for r in pts])
                mk = "o" if tr == "orig" else ("^" if tr.startswith("pow") else "s")
                ax.errorbar(x, y.mean(), yerr=y.std(ddof=1) if len(y) > 1 else 0, fmt=mk, ms=4,
                            color=col[meth], mfc=col[meth] if tr == "orig" else "white", capsize=1.5)
                if tr in LABELED and meth == "2m":
                    ax.annotate(LABELED[tr], (x, y.mean()), fontsize=6, xytext=(0, 6), ha="center",
                                textcoords="offset points", color=col[meth])
        ax.set_title(f"projector: {pl}")
        ax.set_xlabel(r"$\log_{10}$ EP distance (whitened)")
    axs[0].set_ylabel("test accuracy (%)")
    axs[0].plot([], [], "o", color=col["ep"], label="EP")
    axs[0].plot([], [], "o", color=col["2m"], label="2M")
    axs[0].plot([], [], "^", color="k", mfc="white", label="pow (less Gaussian)")
    axs[0].plot([], [], "s", color="k", mfc="white", label="RBIG (more Gaussian)")
    fig.tight_layout(w_pad=0.8, rect=(0, 0, 1, 0.9))
    fig.legend(frameon=False, loc="upper center", ncol=4, handletextpad=0.2, columnspacing=1.0)
    os.makedirs(FIG, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"h2b_proj.{ext}"), bbox_inches="tight", dpi=300)
    print("wrote", os.path.join(FIG, "h2b_proj.{pdf,png}"))


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "legend.fontsize": 6,
                         "xtick.labelsize": 6, "ytick.labelsize": 6,
                         "axes.spines.top": False, "axes.spines.right": False})
    return plt


def _save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), bbox_inches="tight", dpi=300)
    print("wrote", os.path.join(FIG, f"{name}.{{pdf,png}}"))


def h1_compact():
    """figures/h1_synthetic.pdf at LNCS width (data: results/synthetic/h1.json)."""
    plt = _style()
    r = json.load(open(os.path.join(ROOT, "results", "synthetic", "h1.json")))
    col = {32: "#d1495b", 128: "#2e86ab", 512: "#3d3d3d"}
    titles = {"iso": "isotropic task prior", "top": "signal on high-variance axes",
              "bottom": "signal on low-variance axes"}
    fig, axes = plt.subplots(1, 3, figsize=(4.8, 1.75))
    for ax, task in zip(axes, ("iso", "top", "bottom")):
        for n in (32, 128, 512):
            sel = sorted((x for x in r["results"] if x["task"] == task and x["n"] == n), key=lambda x: x["gamma"])
            g = [x["gamma"] for x in sel]
            ax.plot(g, [x["risk_min"] for x in sel], "-o", ms=2.5, lw=1.2, color=col[n], label=f"n={n}, tuned")
            ax.plot(g, [x["risk_lam0"] for x in sel], "--", lw=0.9, color=col[n], alpha=0.8,
                    label=f"n={n}, penalty$\\to$0")
        ax.set_yscale("log")
        ax.set_title(titles[task])
        ax.set_xlabel(r"anisotropy $\gamma$")
    axes[0].set_ylabel("excess risk")
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=0.6, rect=(0, 0, 1, 0.84))
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False,
               handlelength=2.2, columnspacing=1.2)
    _save(fig, "h1_compact")


def h4_compact():
    """figures/h4.pdf at LNCS width (data: results/posthoc/h4.json, written by h4_analysis.py)."""
    plt = _style()
    d = json.load(open(os.path.join(OUT, "h4.json")))
    ck, fin, fam = d["checkpoints"], d["finals"], d["families"]
    alphas = np.round(np.linspace(0, 1, 21), 2)
    fig, ax = plt.subplots(1, 3, figsize=(4.8, 1.75))
    ep = [p for p in ck if p["test"] == "ep" and p["lamb"] > 0]
    lams = sorted({p["lamb"] for p in ep})
    cmap = plt.get_cmap("viridis")
    col = {lam: cmap(i / max(1, len(lams) - 1)) for i, lam in enumerate(lams)}
    for lam in lams:
        g = [p for p in ep if p["lamb"] == lam]
        ax[0].scatter([p["loss"] for p in g], [p["acc"] * 100 for p in g], s=[2 + p["epoch"] / 6 for p in g],
                      color=col[lam], label=f"$\\lambda$={lam:g}", alpha=.8, lw=0)
    ax[0].set_xscale("log")
    ax[0].set_xlabel("training loss")
    ax[0].set_ylabel("online probe acc. (%)")
    ax[0].set_title("(a) EP, all checkpoints")
    lam_handles, lam_labels = ax[0].get_legend_handles_labels()  # shared by the circles of panel (b)
    f50 = [p for p in fin if p["test"] == "ep" and p["E"] == 50 and p["lamb"] > 0]
    for p in f50:
        mk = "o" if p["n"] == 256 else ("^" if p["est"] == "V" else "v")
        ax[1].scatter(p["loss"], p["acc"] * 100, color=col.get(p["lamb"], "k"), marker=mk, s=12, lw=0)
    ax[1].scatter([], [], marker="^", color="0.4", s=12, lw=0, label="chunked V")
    ax[1].scatter([], [], marker="v", color="0.4", s=12, lw=0, label="chunked U")
    ax[1].legend(frameon=False, loc="upper right", handletextpad=0.1, borderpad=0, labelspacing=0.2)
    ax[1].set_xscale("log")
    ax[1].set_xlabel("final training loss")
    ax[1].set_ylabel("linear probe acc. (%)")
    ax[1].set_title("(b) final, 50 epochs")
    for k, c, lab in (("EP all (ckpt)", "C0", "all EP"), ("EP full-batch V, no chunk (ckpt)", "C4", "full-batch V")):
        ax[2].plot(alphas, [-v if v is not None else np.nan for v in fam[k]["c_alpha"]], "-", color=c, label=lab)
    ax[2].axhline(-fam["EP all (ckpt)"]["within_epoch"]["mean_rho"], color="C1", ls=":", label="within epoch")
    ax[2].set_xlabel(r"$\alpha$ in loss$/\lambda^\alpha$")
    ax[2].set_ylabel(r"$-\rho$(loss, acc.)")
    ax[2].set_title(r"(c) rank correlation")
    ax[2].legend(frameon=False, loc="lower left", handlelength=1.5, borderpad=0, labelspacing=0.2)
    # one row of lambda colours above the panels: inside panel (a) every corner hides some checkpoints
    fig.tight_layout(w_pad=0.4, rect=(0, 0, 1, 0.92))
    fig.legend(lam_handles, lam_labels, loc="upper center", ncol=len(lam_labels), frameon=False,
               handletextpad=0.1, columnspacing=1.2, markerscale=1.5)
    _save(fig, "h4_compact")


if __name__ == "__main__":
    h2b_proj()
    h1_compact()
    h4_compact()
