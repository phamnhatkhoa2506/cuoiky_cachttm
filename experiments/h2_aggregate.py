"""Aggregate H2 results (EP vs 2M vs EJB) from every downloaded metrics.json.

Usage: python experiments/h2_aggregate.py
Writes results/posthoc/h2_summary.json and prints markdown tables.
"""
from __future__ import annotations

import glob
import json
import math
import os
import statistics as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

METRICS = [  # (label, path inside metrics.json)
    ("bb lin", ("probes", "backbone", "linear_std", "test_acc")),
    ("bb lin raw", ("probes", "backbone", "linear_raw", "test_acc")),
    ("bb kNN cos", ("probes", "backbone", "knn_cos", "test_acc")),
    ("bb kNN L2", ("probes", "backbone", "knn_l2", "test_acc")),
    ("bb kernel", ("probes", "backbone", "kernel", "test_acc")),
    ("proj lin", ("probes", "proj", "linear_std", "test_acc")),
    ("proj kNN cos", ("probes", "proj", "knn_cos", "test_acc")),
    ("bb eff rank", ("diag", "backbone", "spectrum", "eff_rank")),
    ("proj EP dist", ("diag", "proj", "gauss_raw", "ep_dist", "mean")),
    ("proj |kurt|", ("diag", "proj", "gauss_raw", "abs_excess_kurt", "mean")),
]
PCT = {m[0] for m in METRICS if m[1][-1] == "test_acc"}


def get(d, path):
    for k in path:
        d = d[k]
    return float(d)


def load_runs():
    runs = {}
    pats = ["results/dl_*/runs/*/metrics.json", "results/dl_*/export/runs/*/metrics.json",
            "results/dl_*/results/runs/*/metrics.json"]
    for pat in pats:
        for f in sorted(glob.glob(os.path.join(ROOT, pat))):
            m = json.load(open(f))
            if m.get("status") != "done":
                continue
            m["_dir"] = os.path.dirname(f)
            runs.setdefault(m["config"]["name"], m)
    return runs


def online_curve(m):
    rows = [json.loads(line) for line in open(os.path.join(m["_dir"], "log.jsonl")) if line.strip()]
    pts = [(r["epoch"] + 1, r["online_acc"]) for r in rows if "online_acc" in r]
    return [p[0] for p in pts], [p[1] * 100 for p in pts]


def plot(groups, sel, main_tab):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "figure.dpi": 150,
                         "axes.spines.top": False, "axes.spines.right": False})
    col = {"ep": "#2e86ab", "2m": "#d1495b", "ejb": "#7a7a7a"}
    name = {"ep": "EP", "2m": "2M", "ejb": "EJB"}
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.4), gridspec_kw={"width_ratios": [1.25, 1]})

    ax = axs[0]
    probes = ["bb lin", "bb kNN cos", "bb kNN L2", "bb kernel", "proj lin", "proj kNN cos"]
    xt = ["lin", "kNN cos", "kNN L2", "kernel", "proj lin", "proj kNN"]
    for j, k in enumerate(("ep", "2m")):
        for i, p in enumerate(probes):
            v = [x * 100 for x in main_tab[p][k]]
            mu = st.mean(v)
            sd = st.stdev(v) if len(v) > 1 else 0
            ax.errorbar(i + (j - 0.5) * 0.25, mu, yerr=sd, fmt="o", ms=3.5, color=col[k], capsize=2,
                        label=f"{name[k]} (n={len(v)})" if i == 0 else None)
            ax.scatter([i + (j - 0.5) * 0.25 + 0.06] * len(v), v, s=4, color=col[k], alpha=0.4, lw=0)
    ax.set_xticks(range(len(probes)), xt)
    ax.set_ylabel("test acc. (%)")
    ax.set_title("CIFAR-10, 100 ep: probes (mean ± sd over seeds)")
    ax.legend(frameon=False, loc="lower left")

    ax = axs[1]
    for k in ("ep", "2m"):
        for i, s in enumerate(sorted(groups.get(k, {}))):
            x, y = online_curve(groups[k][s])
            ax.plot(x, y, "-", color=col[k], lw=1, alpha=0.8, label=f"{name[k]} 100 ep" if i == 0 else None)
    for k, m in sel.items():
        if m:
            x, y = online_curve(m)
            ax.plot(x, y, "--", color=col[k], lw=1, marker="." if k == "ejb" else None,
                    label=f"{name[k]} 50 ep")
    ax.set_xlabel("epoch")
    ax.set_ylabel("online probe acc. (%)")
    ax.set_title("Online linear probe during training")
    ax.legend(frameon=False, ncol=2, loc="lower right")
    fig.tight_layout()
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    fig.savefig(os.path.join(ROOT, "figures", "h2.pdf"), bbox_inches="tight")


def t_pvalue(diffs):
    """Two-sided paired t-test p-value (Student t CDF via regularized incomplete beta)."""
    n = len(diffs)
    if n < 2:
        return float("nan")
    sd = st.stdev(diffs)
    if sd == 0:
        return 0.0
    t = st.mean(diffs) / (sd / math.sqrt(n))
    df = n - 1
    x = df / (df + t * t)
    return _betainc(df / 2, 0.5, x)


def _betainc(a, b, x, it=200):
    # regularized incomplete beta I_x(a, b), continued fraction (Numerical Recipes betacf)
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    if x > (a + 1) / (a + b + 2):
        return 1 - _betainc(b, a, 1 - x, it)
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lbeta + a * math.log(x) + b * math.log(1 - x))
    tiny = 1e-30
    c, d = 1.0, 1 - (a + b) * x / (a + 1)
    d = 1 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, it):
        for num in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
                    -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
            d = 1 + num * d
            d = 1 / (d if abs(d) > tiny else tiny)
            c = 1 + num / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
    return front * h / a


def fmt(label, xs):
    s = 100 if label in PCT else 1
    nd = 4 if max(abs(x) for x in xs) * s < 0.1 else 2
    if len(xs) == 1:
        return f"{xs[0] * s:.{nd}f}"
    return f"{st.mean(xs) * s:.{nd}f} ± {st.stdev(xs) * s:.{nd}f}"


def main():
    runs = load_runs()
    out = {"runs": sorted(runs)}

    # ---- C10, 100 ep, 3 seeds -----------------------------------------------------------------
    groups = {}
    for m in runs.values():
        c = m["config"]
        if c["dataset"] == "cifar10" and c["epochs"] == 100 and c["lamb"] == 0.02:
            groups.setdefault(c["test"], {})[c["seed"]] = m
    seeds = sorted(set(groups.get("ep", {})) & set(groups.get("2m", {})))
    print(f"## CIFAR-10, 100 ep, λ=0.02 — EP seeds {sorted(groups.get('ep', {}))}, "
          f"2M seeds {sorted(groups.get('2m', {}))}; paired on {seeds}\n")
    print("| metric | EP | 2M | EP−2M (paired) | p (paired t) |\n|---|---|---|---|---|")
    main_tab = {}
    for label, path in METRICS:
        ep = [get(groups["ep"][s], path) for s in sorted(groups.get("ep", {}))]
        tm = [get(groups["2m"][s], path) for s in sorted(groups.get("2m", {}))]
        diffs = [get(groups["ep"][s], path) - get(groups["2m"][s], path) for s in seeds]
        p = t_pvalue(diffs)
        main_tab[label] = {"ep": ep, "2m": tm, "paired_diff": diffs, "p": p}
        print(f"| {label} | {fmt(label, ep)} | {fmt(label, tm)} | {fmt(label, diffs) if diffs else '-'} | "
              f"{p:.3f} |")
    out["c10_100ep"] = main_tab

    # ---- equal budget 50 ep, seed 0, λ=0.02: EP / 2M / EJB --------------------------------------
    print("\n## CIFAR-10, 50 ep, λ=0.02, seed 0 — EP vs 2M vs EJB\n")
    sel = {c: next((m for m in runs.values() if m["config"]["dataset"] == "cifar10"
                    and m["config"]["epochs"] == 50 and m["config"]["lamb"] == 0.02
                    and m["config"]["test"] == c and m["config"]["estimator"] == "V"
                    and m["config"].get("chunk") is None and m["config"]["seed"] == 0), None)
           for c in ("ep", "2m", "ejb")}
    print("runs:", {k: (m["config"]["name"] if m else None) for k, m in sel.items()}, "\n")
    print("| metric | EP | 2M | EJB |\n|---|---|---|---|")
    tab50 = {}
    for label, path in METRICS:
        vals = {}
        for k, m in sel.items():
            try:
                vals[k] = get(m, path) if m else None
            except KeyError:
                vals[k] = None
        tab50[label] = vals
        print(f"| {label} | " + " | ".join(fmt(label, [v]) if v is not None else "-" for v in vals.values()) + " |")
    out["c10_50ep"] = {"runs": {k: (m["config"]["name"] if m else None) for k, m in sel.items()}, **tab50}

    # ---- CIFAR-100 ----------------------------------------------------------------------------
    c100 = {m["config"]["test"]: m for m in runs.values() if m["config"]["dataset"] == "cifar100"}
    if c100:
        print("\n## CIFAR-100, 100 ep, seed 0\n")
        print("| metric | EP | 2M | EP−2M |\n|---|---|---|---|")
        tab = {}
        for label, path in METRICS:
            v = {k: get(m, path) for k, m in c100.items()}
            tab[label] = v
            if "ep" in v and "2m" in v:
                print(f"| {label} | {fmt(label, [v['ep']])} | {fmt(label, [v['2m']])} | "
                      f"{fmt(label, [v['ep'] - v['2m']])} |")
        out["c100"] = tab

    os.makedirs(os.path.join(ROOT, "results", "posthoc"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "posthoc", "h2_summary.json"), "w") as f:
        json.dump(out, f, indent=1)
    plot(groups, sel, main_tab)


if __name__ == "__main__":
    main()
