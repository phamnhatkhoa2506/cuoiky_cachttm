"""Figures and formula images for the 15-minute talk (H1 + H3 only).

Called by: nothing (run by hand before build_slides.js).
Inputs : results/synthetic/h3_B.json, results/synthetic/h1.json
Outputs: presentation/fig/*.png  (light style, large fonts, sized for a 13.33 x 7.5 in slide)
    python presentation/make_figs.py
"""
from __future__ import annotations

import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402
from matplotlib.text import Text  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results", "synthetic")
OUT = os.path.join(ROOT, "presentation", "fig")
os.makedirs(OUT, exist_ok=True)

for f in ("cambria.ttc", "cambriab.ttf", "cambriai.ttf"):
    p = os.path.join("C:/Windows/Fonts", f)
    if os.path.exists(p):
        font_manager.fontManager.addfont(p)

INK, MUTED, GRID = "#1B2A41", "#5B6B7F", "#D5DCE5"
ORANGE, BLUE = "#C4450C", "#1D5A99"   # V / emphasis, U / Gaussian
plt.rcParams.update({
    "font.family": "Cambria", "mathtext.fontset": "cm", "font.size": 17,
    "axes.titlesize": 18, "axes.labelsize": 17, "legend.fontsize": 15,
    "xtick.labelsize": 15, "ytick.labelsize": 15, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100,
    "savefig.dpi": 220, "axes.titlecolor": INK,
})


def thicken(t, width):
    """Computer Modern strokes are thin on a projector: outline each glyph in its own colour."""
    t.set_path_effects([pe.withStroke(linewidth=width, foreground=t.get_color())])


def save(fig, name):
    for t in fig.findobj(Text):
        s = t.get_text().strip()
        if s.startswith("$") and s.endswith("$") and s.count("$") == 2:
            thicken(t, 0.9)          # pure symbol: full weight
        elif "$" in s:
            thicken(t, 0.35)         # words + symbol: light, so Vietnamese diacritics stay crisp
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


# ------------------------------------------------------------------ formulas
FORMULAS = {
    "f_title": r"$z\sim\mathcal{N}(0,\,I_K)$",
    "f_loss": r"$\mathcal{L}=\frac{1-\lambda}{V}\sum_{v=1}^{V}\|\bar{z}-z_v\|^2"
              r"+\frac{\lambda}{V}\sum_{v=1}^{V}\mathrm{SIGReg}\left(\{z_{v,i}\}_{i=1}^{n}\right)$",
    "f_ep": r"$\mathrm{EP}_n=n\int\;\;w(t)\,\left|\hat{\varphi}_n(t)-\psi(t)\right|^2dt,"
            r"\qquad \psi(t)=e^{-t^2/2}$",
    "f_p1": r"$(W^{\top}z)^{\top}\,W^{-1}\beta\;=\;z^{\top}\beta$",
    "f_p2": r"$\hat{\beta}_{\mathrm{ridge}}(ZW)=\mathbb{E}\left[\beta\,|\,y\right],"
            r"\qquad \beta\sim\mathcal{N}\left(0,\ \frac{\sigma^2}{\lambda}\,WW^{\top}\right)$",
    "f_p2b": r"$WW^{\top}\propto\Omega$",
    "f_bias": r"$\mathbb{E}\left[|\hat{\varphi}_n(t)|^2\right]=|\varphi(t)|^2"
              r"+\frac{1-|\varphi(t)|^2}{n}$",
    "f_bias2": r"$\mathbb{E}\left[\mathrm{EP}_n\right]=n\,L(P)+B(P)$",
    "f_p3": r"$s^{\star}=1-\frac{2(1+b)}{3n}+O(n^{-2})$",
    "f_p3b": r"$s^{\star}\approx 1-\frac{1}{n}$",
    "f_p4": r"$\frac{n|\hat{\varphi}_n|^2-1}{n-1}=\frac{1}{n(n-1)}\sum_{j\neq k}"
            r"\cos\left(t(x_j-x_k)\right)$",
    "f_p4b": r"$\mathbb{E}\left[\mathrm{EP}^{U}_n\right]=n\,L(P)$",
}


def formulas():
    for name, tex in FORMULAS.items():
        fig = plt.figure(figsize=(0.1, 0.1))
        thicken(fig.text(0, 0, tex, fontsize=40, color=INK), 1.6)
        fig.savefig(os.path.join(OUT, name + ".png"), bbox_inches="tight", pad_inches=0.15,
                    transparent=True, dpi=200)
        plt.close(fig)
    print("wrote", len(FORMULAS), "formula images")


# ------------------------------------------------------------------ SIGReg slicing
def fig_slice():
    rng = np.random.default_rng(3)
    z = rng.standard_normal((600, 2))
    th = np.deg2rad(28)
    a = np.array([np.cos(th), np.sin(th)])
    x = z @ a
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4), gridspec_kw={"width_ratios": [1, 1.25]})
    ax1.scatter(z[:, 0], z[:, 1], s=9, color=BLUE, alpha=0.45, lw=0)
    ax1.plot([-3.6 * a[0], 3.6 * a[0]], [-3.6 * a[1], 3.6 * a[1]], color=ORANGE, lw=3)
    ax1.add_patch(FancyArrowPatch((0, 0), (2.6 * a[0], 2.6 * a[1]), arrowstyle="-|>", mutation_scale=26,
                                  color=ORANGE, lw=3))
    ax1.text(2.75 * a[0] + 0.05, 2.75 * a[1] + 0.25, r"$a$", color=ORANGE, fontsize=26)
    ax1.set_xlim(-3.8, 3.8); ax1.set_ylim(-3.8, 3.8); ax1.set_aspect("equal")
    ax1.set_xticks([]); ax1.set_yticks([])
    ax1.set_title(r"embedding $z\in\mathbb{R}^K$ (vẽ $K=2$)")
    ax2.hist(x, bins=30, density=True, color=BLUE, alpha=0.55, edgecolor="white")
    t = np.linspace(-4, 4, 300)
    ax2.plot(t, np.exp(-t ** 2 / 2) / np.sqrt(2 * np.pi), color=INK, lw=2.6, label=r"$\mathcal{N}(0,1)$")
    ax2.set_title(r"histogram của $a^{\top}z$  so với  $\mathcal{N}(0,1)$")
    ax2.set_yticks([]); ax2.set_xlim(-4, 4)
    ax2.legend(frameon=False, loc="upper right")
    fig.tight_layout(w_pad=3)
    save(fig, "slice.png")


# ------------------------------------------------------------------ Prop 1
def fig_p1():
    rng = np.random.default_rng(7)
    n = 160
    yv = np.repeat([0, 1], n // 2)
    z = np.c_[rng.normal(np.where(yv == 1, 2.2, -2.2), 1.6), rng.normal(0, 1.0, n)]
    Z = np.c_[z, np.ones(n)]
    beta = np.linalg.lstsq(Z, 2 * yv - 1, rcond=None)[0]
    W = np.diag([1 / z[:, 0].std(), 1 / z[:, 1].std()])
    zw = z @ W
    beta_w = np.r_[np.linalg.solve(W, beta[:2]), beta[2]]
    tests = np.array([[-0.6, 0.55], [0.9, -0.5], [0.15, 0.2]])
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={"width_ratios": [2.6, 1]})
    for ax, pts, b, title, T in ((axes[0], z, beta, "tọa độ gốc  $z$", np.eye(2)),
                                 (axes[1], zw, beta_w, "sau whitening  $z' = W^{\\top}z$", W)):
        ax.scatter(pts[yv == 0, 0], pts[yv == 0, 1], s=16, color=BLUE, alpha=0.55, lw=0)
        ax.scatter(pts[yv == 1, 0], pts[yv == 1, 1], s=16, color=ORANGE, alpha=0.55, lw=0)
        lim = np.abs(pts).max(0) * 1.15
        ys = np.linspace(-lim[1], lim[1], 10)
        ax.plot(-(b[1] * ys + b[2]) / b[0], ys, color=INK, lw=2.6)
        tp = tests @ T
        for p, raw in zip(tp, tests):
            side = raw @ beta[:2] + beta[2] > 0
            ax.scatter(*p, s=320, marker="*", color=ORANGE if side else BLUE, edgecolor=INK, lw=1.3, zorder=5)
        ax.set_xlim(-lim[0], lim[0]); ax.set_ylim(-lim[1], lim[1])
        ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
        ax.set_title(title)
    fig.tight_layout(w_pad=3)
    save(fig, "p1.png")


# ------------------------------------------------------------------ Prop 2
def fig_p2():
    K = 10
    lam = (np.arange(1, K + 1) ** -1.6); lam = lam / lam.mean()
    sig = np.zeros(K, bool); sig[:2] = True
    alpha = 0.35
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, g, title in ((axes[0], 1.0, r"giữ phổ gốc ($\gamma=1$)"), (axes[1], 0.0, r"whitening ($\gamma=0$)")):
        lg = lam ** g; lg = lg / lg.mean()
        keep = lg / (lg + alpha)
        ax.bar(np.arange(1, K + 1), keep, color=[ORANGE if s else "#9AA9BA" for s in sig], width=0.72)
        ax.set_title(title)
        ax.set_xticks([1, 5, 10]); ax.set_xlabel("hướng chính $k$ (phương sai giảm dần)")
        ax.set_ylim(0, 1.12)
    axes[0].set_ylabel("ridge giữ lại")
    axes[0].text(2.9, 0.86, "hướng mang nhãn", color=ORANGE, fontsize=16)
    axes[0].text(5.6, 0.6, "hướng nhiễu\nbị nén mạnh", color=MUTED, fontsize=16)
    axes[1].text(2.0, 0.82, "nhiễu được giữ\nngang tín hiệu", color=MUTED, fontsize=16)
    fig.tight_layout(w_pad=2)
    save(fig, "p2.png")


# ------------------------------------------------------------------ bias: pair matrix
def fig_pairs():
    n = 7
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
    for ax, drop, title in ((axes[0], False, r"V: trung bình cả $n^2$ ô"),
                            (axes[1], True, r"U: bỏ đường chéo, chia $n(n-1)$")):
        for j in range(n):
            for k in range(n):
                diag = j == k
                if diag and drop:
                    ax.add_patch(Rectangle((k, n - 1 - j), 0.92, 0.92, facecolor="white", edgecolor=GRID,
                                           lw=1.2, hatch="//"))
                    continue
                ax.add_patch(Rectangle((k, n - 1 - j), 0.92, 0.92,
                                       facecolor=ORANGE if diag else BLUE, alpha=0.9 if diag else 0.35, lw=0))
                if diag:
                    ax.text(k + 0.46, n - 1 - j + 0.46, "1", ha="center", va="center", color="white",
                            fontsize=16, fontweight="bold")
        ax.set_xlim(-0.1, n); ax.set_ylim(-0.1, n); ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(title)
    fig.text(0.5, -0.02, r"ô $(j,k)$ $=\cos\left(t(x_j-x_k)\right)$;  ô chéo $j=k$ luôn bằng 1, "
             "không phụ thuộc dữ liệu", ha="center", fontsize=16, color=MUTED)
    fig.tight_layout(w_pad=3)
    save(fig, "pairs.png")


# ------------------------------------------------------------------ Prop 3 bowl
def _L(s, b):
    return np.sqrt(np.pi) * (1 / np.sqrt(b + s ** 2) - 2 / np.sqrt(b + (s ** 2 + 1) / 2) + 1 / np.sqrt(b + 1))


def _B(s, b):
    return np.sqrt(np.pi) * (1 / np.sqrt(b) - 1 / np.sqrt(b + s ** 2))


def fig_p3():
    b = 0.5
    s = np.linspace(0.45, 1.35, 800)
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    cols = {np.inf: INK, 32: "#5B8FC7", 8: BLUE, 4: ORANGE}
    for n in (np.inf, 32, 8, 4):
        f = _L(s, b) + (0 if np.isinf(n) else _B(s, b) / n)
        i = f.argmin()
        lab = r"$n=\infty$ (chỉ $L$)" if np.isinf(n) else f"$n={int(n)}$"
        ax.plot(s, f - f[i], color=cols[n], lw=3, label=lab)
        ax.scatter(s[i], 0, s=110, color=cols[n], zorder=5, edgecolor="white", lw=1.5)
    ax.axvline(1, color=MUTED, ls="--", lw=1.5)
    ax.text(1.015, 0.063, r"$s=1$", color=MUTED, fontsize=16)
    ax.set_xlabel(r"độ lệch chuẩn $s$ của embedding")
    ax.set_ylabel(r"$L(s)+B(s)/n$  (dời về 0)")
    ax.set_ylim(-0.003, 0.07); ax.set_yticks([])
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    save(fig, "p3.png")


# ------------------------------------------------------------------ H3 synthetic
def fig_h3sim():
    rb = json.load(open(os.path.join(RES, "h3_B.json")))
    d = defaultdict(list)
    for x in rb:
        d[(x["est"], x["n"])].append(x["std_mean"])
    ns = sorted({x["n"] for x in rb})
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    nn = np.array(ns, float)
    ax.plot(nn, 1 - 1 / nn, color=INK, ls=":", lw=2.4, label=r"dự đoán $1-1/n$")
    for est, c, lab in (("V", ORANGE, "V-statistic (gốc)"), ("U", BLUE, "U-statistic (sửa)")):
        m = [np.mean(d[(est, n)]) for n in ns]
        ax.plot(ns, m, "-o", color=c, lw=3, ms=9, label=lab)
    ax.axhline(1, color=GRID, lw=1.5, zorder=0)
    ax.set_xscale("log", base=2)
    ax.set_xlabel(r"số mẫu SIGReg $n$")
    ax.set_ylabel("độ lệch chuẩn embedding")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    save(fig, "h3_sim.png")


# ------------------------------------------------------------------ H1 synthetic
def fig_h1sim():
    r = json.load(open(os.path.join(RES, "h1.json")))
    rows = r["results"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True)
    for ax, task, title in ((axes[0], "top", "nhãn nằm trên hướng phương sai lớn"),
                            (axes[1], "bottom", "nhãn nằm trên hướng phương sai nhỏ")):
        sel = sorted((x for x in rows if x["task"] == task and x["n"] == 32), key=lambda x: x["gamma"])
        g = [x["gamma"] for x in sel]
        ax.plot(g, [x["risk_min"] for x in sel], "-o", color=ORANGE, lw=3, ms=9, label="ridge, phạt tối ưu")
        ax.plot(g, [x["risk_lam0"] for x in sel], "--", color=MUTED, lw=2.4, label="phạt → 0")
        ax.set_yscale("log")
        ax.set_title(title, fontsize=17)
        ax.set_xlabel(r"mức bất đẳng hướng $\gamma$  (0 = đẳng hướng)")
        ax.set_xticks([0, 1, 2])
        ax.set_yticks([0.1, 0.2, 0.5, 1, 2]); ax.set_yticklabels(["0.1", "0.2", "0.5", "1", "2"])
        ax.minorticks_off()
    axes[0].set_ylabel(r"excess risk ($n=32$)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.1))
    fig.tight_layout(w_pad=2)
    save(fig, "h1_sim.png")


if __name__ == "__main__":
    formulas()
    fig_slice()
    fig_p1()
    fig_p2()
    fig_pairs()
    fig_p3()
    fig_h3sim()
    fig_h1sim()
