"""LeJEPA training loop (Alg. 2 of the paper, ResNet variant: all views are global).

Usage:
    python -m lejepa_mini.train --run h2m_ep_s0 --out results/runs --data-root data
    python -m lejepa_mini.train --run smoke --set epochs=1 --set lamb=0.1

Outputs in <out>/<run>/:
    config.json   resolved config
    log.jsonl     one line per epoch (train losses, timing) and per eval (online probe, diagnostics)
    metrics.json  final offline probes + diagnostics, status in {running, done, diverged}
    features.npz  (optional) fp16 backbone/projector features of train and test sets
    ckpt.pt       resume checkpoint (deleted at the end unless keep_ckpt)
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from . import augment, configs, data, diagnostics, evaluate
from .model import Encoder
from .sigreg import SIGReg


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, torch.Tensor):
        return o.tolist()
    return str(o)


def _dump(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_json_default)
    os.replace(tmp, path)


def lejepa_loss(z: torch.Tensor, sigreg: nn.Module, lamb: float):
    """z: (V, B, K). Prediction: every view predicts the mean of the (global) views."""
    inv = (z.mean(0, keepdim=True) - z).square().mean()
    sig = sigreg(z)
    return (1 - lamb) * inv + lamb * sig, inv, sig


@torch.no_grad()
def extract(model: Encoder, x_uint8: torch.Tensor, batch: int = 1024, amp: bool = False):
    model.eval()
    hs, zs = [], []
    for i in range(0, x_uint8.size(0), batch):
        xb = augment.clean(x_uint8[i:i + batch])
        with torch.autocast(xb.device.type, dtype=torch.float16, enabled=amp):
            h, z = model(xb)
        hs.append(h.float())
        zs.append(z.float())
    model.train()
    return torch.cat(hs), torch.cat(zs)


def train(cfg: dict, out_root: str, data_root: str = "data") -> dict:
    run_dir = os.path.join(out_root, cfg["name"])
    os.makedirs(run_dir, exist_ok=True)
    metrics_path = os.path.join(run_dir, "metrics.json")
    if os.path.exists(metrics_path):
        prev = json.load(open(metrics_path))
        if prev.get("status") in ("done", "diverged"):
            print(f"[{cfg['name']}] already {prev['status']}, skipping")
            return prev
    _dump(os.path.join(run_dir, "config.json"), cfg)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg["amp"]) and device.type == "cuda"
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    d = data.load(cfg["dataset"], data_root)
    n_classes = data.N_CLASSES[cfg["dataset"]]
    x_tr, y_tr = d["x_train"].to(device), d["y_train"].to(device)
    x_te, y_te = d["x_test"].to(device), d["y_test"].to(device)
    _, val_idx = data.train_val_indices(x_tr.size(0))

    model = Encoder(cfg["backbone"], cfg["proj_dim"], cfg["proj_hidden"]).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    probe = nn.Sequential(nn.LayerNorm(model.feat_dim), nn.Linear(model.feat_dim, n_classes)).to(device)
    sigreg = SIGReg(cfg["test"], cfg["num_slices"], cfg["estimator"], cfg["chunk"], cfg["t_max"],
                    cfg["n_points"], seed_offset=1_000_003 * cfg["seed"]).to(device)

    opt = torch.optim.AdamW([
        {"params": model.parameters(), "lr": cfg["lr"], "weight_decay": cfg["wd"]},
        {"params": probe.parameters(), "lr": 1e-3, "weight_decay": 1e-7},
    ])
    B, V = cfg["batch"], cfg["V"]
    spe = x_tr.size(0) // B
    total, warm = cfg["epochs"] * spe, cfg["warmup_epochs"] * spe

    def lr_factor(step):
        if step < warm:
            return 0.01 + 0.99 * step / max(1, warm)
        prog = (step - warm) / max(1, total - warm)
        return cfg["min_lr_frac"] + (1 - cfg["min_lr_frac"]) * 0.5 * (1 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, [lr_factor, lambda s: 1.0])
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 0
    ckpt_path = os.path.join(run_dir, "ckpt.pt")
    log_path = os.path.join(run_dir, "log.jsonl")
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); probe.load_state_dict(ck["probe"])
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        sigreg.step.fill_(ck["sigreg_step"])
        start_epoch = ck["epoch"] + 1
        print(f"[{cfg['name']}] resumed at epoch {start_epoch}")
    elif os.path.exists(log_path):
        os.remove(log_path)
    _dump(metrics_path, {"status": "running", "epoch": start_epoch})

    log = open(log_path, "a")
    status = "done"
    t_start = time.time()
    for epoch in range(start_epoch, cfg["epochs"]):
        model.train()
        t0 = time.time()
        acc = {"loss": 0.0, "inv": 0.0, "sig": 0.0, "ce": 0.0, "z_std": 0.0}
        perm = torch.randperm(x_tr.size(0), device=device)
        for it in range(spe):
            idx = perm[it * B:(it + 1) * B]
            xb, yb = x_tr[idx], y_tr[idx]
            views = torch.cat([augment.augment(xb, cfg["crop_scale"]) for _ in range(V)])
            if device.type == "cuda":
                views = views.contiguous(memory_format=torch.channels_last)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                h, z = model(views)
            z = z.float().view(V, B, -1)
            loss_lej, inv, sig = lejepa_loss(z, sigreg, cfg["lamb"])
            ce = F.cross_entropy(probe(h.detach().float()), yb.repeat(V))
            loss = loss_lej + ce
            if not torch.isfinite(loss):
                status = "diverged"
                break
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            acc["loss"] += loss_lej.item(); acc["inv"] += inv.item(); acc["sig"] += sig.item()
            acc["ce"] += ce.item(); acc["z_std"] += z.detach().std(1).mean().item()
        if status == "diverged":
            print(f"[{cfg['name']}] non-finite loss at epoch {epoch}")
            break
        rec = {"epoch": epoch, **{k: v / spe for k, v in acc.items()}, "lr": sched.get_last_lr()[0],
               "sec": time.time() - t0}
        last = epoch == cfg["epochs"] - 1
        if (epoch + 1) % cfg["eval_every"] == 0 or last:
            h_te, z_te = extract(model, x_te, amp=use_amp)
            with torch.no_grad():
                rec["online_acc"] = (probe(h_te).argmax(1) == y_te).float().mean().item()
            rec["proj_diag"] = {
                "z_std": z_te.std(0).mean().item(),
                "eff_rank": diagnostics.spectrum(z_te)["eff_rank"],
                "ep_dist": diagnostics.directional_gaussianity(z_te, 256)["ep_dist"]["mean"],
            }
            torch.save({"model": model.state_dict(), "probe": probe.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                        "sigreg_step": int(sigreg.step), "epoch": epoch}, ckpt_path)
        log.write(json.dumps(rec, default=_json_default) + "\n")
        log.flush()
        print(f"[{cfg['name']}] ep {epoch:3d} loss {rec['loss']:.4f} inv {rec['inv']:.4f} sig {rec['sig']:.3f} "
              f"z_std {rec['z_std']:.3f} {rec['sec']:.1f}s" + (f" online {rec['online_acc']:.4f}" if "online_acc" in rec else ""),
              flush=True)
    log.close()

    result = {"status": status, "config": cfg, "train_seconds": time.time() - t_start,
              "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"}
    if status == "done" and cfg["final_eval"]:
        h_tr, z_tr = extract(model, x_tr, amp=use_amp)
        h_te, z_te = extract(model, x_te, amp=use_amp)
        feats = {"backbone": (h_tr, h_te), "proj": (z_tr, z_te)}
        t0 = time.time()
        result["probes"] = evaluate.full_eval(feats, y_tr, y_te, n_classes, val_idx)
        result["diag"] = {k: diagnostics.summarize(v[1]) for k, v in feats.items()}
        result["eval_seconds"] = time.time() - t0
        if cfg["save_features"]:
            np.savez_compressed(os.path.join(run_dir, "features.npz"),
                                h_tr=h_tr.half().cpu().numpy(), h_te=h_te.half().cpu().numpy(),
                                z_tr=z_tr.half().cpu().numpy(), z_te=z_te.half().cpu().numpy(),
                                y_tr=y_tr.cpu().numpy(), y_te=y_te.cpu().numpy())
        if cfg["keep_ckpt"]:
            torch.save(model.state_dict(), os.path.join(run_dir, "model.pt"))
    _dump(metrics_path, result)
    if os.path.exists(ckpt_path) and status == "done":
        os.remove(ckpt_path)
    return result


def _parse_set(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        try:
            out[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            out[k] = v
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="name in lejepa_mini.configs (or comma-separated list)")
    p.add_argument("--out", default="results/runs")
    p.add_argument("--data-root", default="data")
    p.add_argument("--set", action="append", help="override, e.g. --set epochs=1")
    a = p.parse_args(argv)
    for name in a.run.split(","):
        cfg = configs.get(name)
        cfg.update(_parse_set(a.set))
        res = train(cfg, a.out, a.data_root)
        print(f"[{name}] status={res['status']}")


if __name__ == "__main__":
    main()
