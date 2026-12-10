"""H4: is LeJEPA's loss-accuracy correlation (paper Sec. 6.2, Eq. 8) confounded by lambda / epoch / estimator?

Points come from every finished run (pilot, lambda sweep, H3, H2-main when available):
  checkpoint points: (train loss of epoch e, online-probe acc at e) every eval_every epochs
  final points     : (train loss of last epoch, offline linear-probe test acc on the frozen backbone)
The loss logged is the objective actually optimised, (1-lambda)*inv + lambda*sig, so its scale depends on lambda
(and, for SIGReg with a chunk of n samples, on the estimator's O(1/n) bias -- Prop. 3).

Reported (Spearman rho between loss and accuracy; the paper reports |rho|, lower loss = better):
  pooled           : all points of a family together (as in the paper), and C(alpha) = rho(loss / lambda^alpha, acc)
  within-epoch     : same epoch, different hyper-parameters        (the label-free model-selection question)
  within-lambda    : same lambda (and epoch), different lr / n / estimator / seed
  within-run       : one run across epochs (training-time trend)
  partial          : rank-partial correlation controlling for log(lambda) and epoch
    python experiments/h4_analysis.py
Output: results/posthoc/h4.json, figures/h4.pdf
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
from scipy.stats import rankdata, spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "posthoc")
FIG = os.path.join(ROOT, "figures")
ALPHAS = np.round(np.linspace(0, 1, 21), 2)


def load_runs():
    pats = ["results/runs/*/metrics.json", "results/dl_*/results/runs/*/metrics.json", "results/dl_*/runs/*/metrics.json"]
    runs = {}
    for pat in pats:
        for m in sorted(glob.glob(os.path.join(ROOT, pat))):
            d = os.path.dirname(m)
            name = os.path.basename(d)
            met = json.load(open(m))
            if met.get("status") != "done" or name in runs:
                continue
            cfg = json.load(open(os.path.join(d, "config.json")))
            log = [json.loads(line) for line in open(os.path.join(d, "log.jsonl"))]
            runs[name] = dict(cfg=cfg, log=log, final_acc=met["probes"]["backbone"]["linear_std"]["test_acc"])
    return runs


def points(runs):
    ck, fin = [], []
    for name, r in runs.items():
        c = r["cfg"]
        base = dict(run=name, ds=c["dataset"], test=c["test"], lamb=c["lamb"], est=c["estimator"],
                    n=c["chunk"] or c["batch"],
                    lr=c["lr"], seed=c["seed"], E=c["epochs"])
        for e in r["log"]:
            if "online_acc" in e:
                ck.append(dict(base, epoch=e["epoch"] + 1, loss=e["loss"], inv=e["inv"], sig=e["sig"], acc=e["online_acc"]))
        last = r["log"][-1]
        fin.append(dict(base, epoch=last["epoch"] + 1, loss=last["loss"], inv=last["inv"], sig=last["sig"],
                        acc=r["final_acc"]))
    return ck, fin


def rho(x, y):
    if len(x) < 4 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(spearmanr(x, y)[0])


def partial_rho(x, y, covs):
    """Spearman correlation of x and y after removing (by OLS on ranks) the linear effect of the ranked covariates."""
    rx, ry = rankdata(x), rankdata(y)
    Z = np.column_stack([np.ones(len(x))] + [rankdata(c) for c in covs])
    res = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
    return float(np.corrcoef(res(rx), res(ry))[0, 1])


def grouped(pts, key, min_n=4):
    """Mean of within-group rho, weighted by group size; plus the list of groups."""
    groups = {}
    for p in pts:
        groups.setdefault(key(p), []).append(p)
    out = []
    for k, g in sorted(groups.items(), key=lambda kv: str(kv[0])):
        r = rho([p["loss"] for p in g], [p["acc"] for p in g])
        if r is not None and len(g) >= min_n:
            out.append(dict(group=str(k), n=len(g), rho=r))
    w = sum(o["n"] for o in out)
    return dict(mean_rho=(sum(o["rho"] * o["n"] for o in out) / w) if w else None, groups=out)


def c_alpha(pts):
    lam = np.array([p["lamb"] for p in pts])
    loss = np.array([p["loss"] for p in pts])
    acc = np.array([p["acc"] for p in pts])
    return [rho(loss / lam ** a, acc) for a in ALPHAS]


def analyse(pts, label):
    pts = [p for p in pts if p["lamb"] > 0]  # lambda=0 (collapse) reported separately: C(alpha) undefined
    loss = [p["loss"] for p in pts]
    acc = [p["acc"] for p in pts]
    res = dict(label=label, n_points=len(pts), n_runs=len({p["run"] for p in pts}),
               pooled=rho(loss, acc), c_alpha=c_alpha(pts),
               lambda_vs_acc=rho([p["lamb"] for p in pts], acc),
               partial_given_lambda_epoch=partial_rho(loss, acc, [np.log([p["lamb"] for p in pts]),
                                                                  [p["epoch"] for p in pts]]),
               within_epoch=grouped(pts, lambda p: p["epoch"]),
               within_lambda_epoch=grouped(pts, lambda p: (p["lamb"], p["epoch"])),
               within_run=grouped(pts, lambda p: p["run"], min_n=4))
    vals = np.array([v if v is not None else np.nan for v in res["c_alpha"]])
    best = int(np.nanargmin(vals)) if np.isfinite(vals).any() else 0
    res["best_alpha"], res["best_c_alpha"] = float(ALPHAS[best]), res["c_alpha"][best]
    return res


def fmt(v):
    return "  n/a" if v is None else f"{v:+.2f}"


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    runs = load_runs()
    ck, fin = points(runs)
    # accuracy scales differ across datasets (C100 ~56% vs C10 ~85%): families are CIFAR-10 only
    ck = [p for p in ck if p["ds"] == "cifar10"]
    fin = [p for p in fin if p["ds"] == "cifar10"]
    fam = {
        "EP all (ckpt)": [p for p in ck if p["test"] == "ep"],
        "EP all (final)": [p for p in fin if p["test"] == "ep"],
        "EP full-batch V, no chunk (ckpt)": [p for p in ck if p["test"] == "ep" and p["est"] == "V" and p["n"] == 256],
        "EP H3 chunked, lambda fixed (final)": [p for p in fin if p["test"] == "ep" and p["run"].startswith("h3_")],
        "2M all (ckpt)": [p for p in ck if p["test"] == "2m"],
    }
    out = {"runs": sorted(runs), "families": {}, "collapse": [p for p in fin if p["lamb"] == 0]}
    print(f"{len(runs)} runs, {len(ck)} checkpoint points, {len(fin)} final points")
    print(f"{'family':40s} pts runs  pooled  bestC(a)  lam~acc  partial  w/in-ep  w/in-lam+ep  w/in-run")
    for k, pts in fam.items():
        if len(pts) < 4:
            continue
        r = analyse(pts, k)
        out["families"][k] = r
        print(f"{k:40s} {r['n_points']:3d} {r['n_runs']:4d}  {fmt(r['pooled'])}  {fmt(r['best_c_alpha'])}@{r['best_alpha']:.2f}"
              f"  {fmt(r['lambda_vs_acc'])}   {fmt(r['partial_given_lambda_epoch'])}   {fmt(r['within_epoch']['mean_rho'])}"
              f"      {fmt(r['within_lambda_epoch']['mean_rho'])}      {fmt(r['within_run']['mean_rho'])}")
    # H3 detail: does the chunk-n estimator bias drive the across-n ranking?
    h3 = [p for p in fin if p["run"].startswith("h3_")]
    if h3:
        out["h3_detail"] = {}
        for est in ("V", "U"):
            g = [p for p in h3 if p["est"] == est]
            acc = [p["acc"] for p in g]
            out["h3_detail"][est] = {f"{k}_acc": rho([p[k] for p in g], acc) for k in ("loss", "sig", "inv")}
            out["h3_detail"][est]["by_n"] = sorted((p["n"], round(p["sig"], 3), round(p["inv"], 4), round(p["acc"], 4))
                                                   for p in g)
        print("H3 final, per estimator:")
        for est, v in out["h3_detail"].items():
            print(f"  {est}: rho(loss,acc) {fmt(v['loss_acc'])} rho(sig,acc) {fmt(v['sig_acc'])} rho(inv,acc) {fmt(v['inv_acc'])}")
            print("     (n, sig, inv, acc):", v["by_n"])
    for p in out["collapse"]:
        print(f"collapse run {p['run']}: loss {p['loss']:.4f} acc {p['acc']:.3f}")
    json.dump(dict(out, checkpoints=ck, finals=fin), open(os.path.join(OUT, "h4.json"), "w"), indent=1)
    plot(ck, fin, out)


def plot(ck, fin, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7})
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.3))
    ep = [p for p in ck if p["test"] == "ep" and p["lamb"] > 0]
    lams = sorted({p["lamb"] for p in ep})
    cmap = plt.get_cmap("viridis")
    col = {lam: cmap(i / max(1, len(lams) - 1)) for i, lam in enumerate(lams)}
    for lam in lams:
        g = [p for p in ep if p["lamb"] == lam]
        ax[0].scatter([p["loss"] for p in g], [p["acc"] for p in g], s=[4 + p["epoch"] / 4 for p in g],
                      color=col[lam], label=f"$\\lambda$={lam:g}", alpha=.8, lw=0)
    ax[0].set_xscale("log")
    ax[0].set_xlabel("train loss (log)")
    ax[0].set_ylabel("online probe acc")
    ax[0].set_title("EP runs, all checkpoints (size = epoch)")
    ax[0].legend(frameon=False, loc="lower left")
    f50 = [p for p in fin if p["test"] == "ep" and p["E"] == 50 and p["lamb"] > 0]
    for p in f50:
        mk = "o" if p["n"] == 256 else ("^" if p["est"] == "V" else "v")
        ax[1].scatter(p["loss"], p["acc"], color=col.get(p["lamb"], "k"), marker=mk, s=14, lw=0)
    ax[1].set_xscale("log")
    ax[1].set_xlabel("final train loss (log)")
    ax[1].set_ylabel("linear probe test acc")
    ax[1].set_title("epoch 50 (o full batch, ^ V / v U chunked)")
    fam = out["families"]
    for k, ls, c, lab in (("EP all (ckpt)", "-", "C0", "pooled, all EP"),
                          ("EP full-batch V, no chunk (ckpt)", "-", "C4", "pooled, full-batch V only")):
        if k in fam:
            ax[2].plot(ALPHAS, [-v if v is not None else np.nan for v in fam[k]["c_alpha"]], ls, color=c, label=lab)
    if "EP all (ckpt)" in fam:
        r = fam["EP all (ckpt)"]
        for key, c, lab in (("within_epoch", "C1", "within epoch"), ("within_lambda_epoch", "C2", "within $\\lambda$+epoch"),
                            ("within_run", "C3", "within run")):
            if r[key]["mean_rho"] is not None:
                ax[2].axhline(-r[key]["mean_rho"], color=c, ls=":", label=lab)
    ax[2].set_xlabel("$\\alpha$ in loss$/\\lambda^\\alpha$")
    ax[2].set_ylabel("$-$Spearman(loss, acc)")
    ax[2].set_title("higher = loss predicts accuracy")
    ax[2].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "h4.pdf"), bbox_inches="tight")
    print("wrote", os.path.join(FIG, "h4.pdf"))


if __name__ == "__main__":
    main()
