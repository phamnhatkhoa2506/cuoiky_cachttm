"""Generate a self-contained Kaggle/Colab notebook that runs a list of registered runs.

The notebook embeds src/lejepa_mini/*.py via %%writefile, downloads CIFAR once, then runs the
queue with one worker per visible GPU (Kaggle "GPU T4 x2" -> 2 runs in parallel) and zips
results (without checkpoints) for download.

    python kaggle/make_notebook.py --name pilot --runs pilot_lr0.0005,pilot_lr0.001,pilot_lr0.002,pilot_collapse_l0
    python kaggle/make_notebook.py --name h2_sweep --prefix h2s_
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
# attached read-only inputs; data.load copies the pickled CIFAR files from /kaggle/input (no slow download)
KAGGLE_DATASETS = ["pankrzysiu/cifar10-python", "fedesoriano/cifar100"]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


LAUNCHER = r'''
import os, subprocess, time, json, shutil, sys, torch
os.makedirs(OUT, exist_ok=True)
n_gpu = max(1, torch.cuda.device_count())
print("GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
queue = list(RUNS)
procs = {}  # gpu -> (name, Popen, logfile)
env_base = dict(os.environ, PYTHONPATH=os.path.join(WORK, "src"), PYTHONUNBUFFERED="1")

def launch(gpu, name):
    log = open(os.path.join(OUT, f"{name}.stdout.txt"), "a")
    env = dict(env_base, CUDA_VISIBLE_DEVICES=str(gpu))
    p = subprocess.Popen([sys.executable, "-m", "lejepa_mini.train", "--run", name, "--out", OUT,
                          "--data-root", DATA] + EXTRA_ARGS, env=env, stdout=log, stderr=subprocess.STDOUT)
    procs[gpu] = (name, p, log)
    print(time.strftime("%H:%M:%S"), f"start {name} on GPU{gpu}", flush=True)

t0 = time.time()
while queue or procs:
    for gpu in range(n_gpu):
        if gpu not in procs and queue:
            launch(gpu, queue.pop(0))
    time.sleep(60)
    for gpu, (name, p, log) in list(procs.items()):
        if p.poll() is not None:
            log.close(); del procs[gpu]
            print(time.strftime("%H:%M:%S"), f"finished {name} (exit {p.returncode})", flush=True)
    # progress: last line of each running log
    for gpu, (name, p, log) in procs.items():
        try:
            last = open(os.path.join(OUT, f"{name}.stdout.txt")).read().strip().splitlines()[-1]
            print(f"  GPU{gpu} {last[:150]}", flush=True)
        except Exception:
            pass
print(f"all done in {(time.time()-t0)/3600:.2f} h")
'''

SUMMARY = r'''
import json, glob, os
rows = []
for m in sorted(glob.glob(os.path.join(OUT, "*", "metrics.json"))):
    r = json.load(open(m)); name = os.path.basename(os.path.dirname(m))
    if r.get("status") != "done" or "probes" not in r:
        print(name, r.get("status")); continue
    b, p = r["probes"]["backbone"], r["probes"]["proj"]
    secs = [json.loads(l)["sec"] for l in open(os.path.join(os.path.dirname(m), "log.jsonl"))]
    rows.append((name, b["linear_std"]["test_acc"], b["knn_cos"]["test_acc"], b["knn_l2"]["test_acc"],
                 p["linear_std"]["test_acc"], p["knn_l2"]["test_acc"], sum(secs)/len(secs)))
print(f"{'run':28s} lin_bb  knn_cos_bb knn_l2_bb  lin_pj  knn_l2_pj  sec/ep")
for r in rows:
    print(f"{r[0]:28s} {r[1]:.4f} {r[2]:.4f}     {r[3]:.4f}     {r[4]:.4f} {r[5]:.4f}     {r[6]:.1f}")
'''

ZIP = r'''
import shutil, os
stage = os.path.join(WORK, "export")
shutil.rmtree(stage, ignore_errors=True)
shutil.copytree(OUT, os.path.join(stage, "runs"), ignore=shutil.ignore_patterns("ckpt.pt", "*.tmp"))
archive = shutil.make_archive(os.path.join(WORK, f"results_{NB_NAME}"), "zip", stage)
print("download:", archive, os.path.getsize(archive) / 1e6, "MB")
'''


def build(name: str, runs: list[str], extra_args: list[str]) -> dict:
    cells = [md(f"""
# LeJEPA mini — `{name}`

Runs: {', '.join(f'`{r}`' for r in runs)}

**Kaggle settings:** Accelerator = *GPU T4 x2* (or P100), Internet = *On* (CIFAR download).
Use *Save Version → Save & Run All (Commit)* so it keeps running in the background.
Results: download `results_{name}.zip` from the Output tab and unzip into `results/` locally.
Re-running resumes unfinished runs from their last checkpoint and skips finished ones.
""")]
    cells.append(code("""
import os
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("lejepa_work")
os.makedirs(os.path.join(WORK, "src", "lejepa_mini"), exist_ok=True)
os.chdir(WORK)
!nvidia-smi --query-gpu=name,memory.total --format=csv
"""))
    for path in sorted(glob.glob(os.path.join(ROOT, "src", "lejepa_mini", "*.py"))):
        src = open(path, encoding="utf-8").read()
        cells.append(code(f"%%writefile src/lejepa_mini/{os.path.basename(path)}\n{src}"))
    cells.append(code(f"""
NB_NAME = {name!r}
RUNS = {runs!r}
EXTRA_ARGS = {extra_args!r}
OUT = os.path.join(WORK, "results", "runs")
DATA = "/tmp/lejepa_data" if WORK.startswith("/kaggle") else os.path.join(WORK, "data")  # keep data out of Output
import sys; sys.path.insert(0, os.path.join(WORK, "src"))
from lejepa_mini import data as _d
for ds in sorted({{__import__('lejepa_mini.configs', fromlist=['get']).get(r)['dataset'] for r in RUNS}}):
    _d.load(ds, DATA)  # download once before workers start
print("ok")
"""))
    cells.append(code(LAUNCHER))
    cells.append(code(SUMMARY))
    cells.append(code(ZIP))
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                         "name": "python3"},
                                          "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def colab_launcher(name: str, runs: list[str], extra_args: list[str]) -> str:
    """Plain-Python script for `colab exec -s S -f kaggle/colab/<name>_launch.py`.

    It writes the package to /content/lejepa_work, then starts the queue (data download + LAUNCHER + SUMMARY + ZIP)
    as a detached process so `colab exec` returns at once. Progress: /content/lejepa_work/queue_<name>.log;
    result: /content/lejepa_work/results_<name>.zip (fetch with `colab download`)."""
    srcs = {os.path.basename(p): open(p, encoding="utf-8").read()
            for p in sorted(glob.glob(os.path.join(ROOT, "src", "lejepa_mini", "*.py")))}
    runner = "\n".join([
        "import os, sys",
        'WORK = "/content/lejepa_work"',
        f"NB_NAME = {name!r}", f"RUNS = {runs!r}", f"EXTRA_ARGS = {extra_args!r}",
        'OUT = os.path.join(WORK, "results", "runs")',
        'DATA = os.path.join(WORK, "data")',
        'sys.path.insert(0, os.path.join(WORK, "src"))',
        "from lejepa_mini import data as _d, configs as _c",
        "for ds in sorted({_c.get(r)['dataset'] for r in RUNS}):",
        "    _d.load(ds, DATA)",
        "print('data ok', flush=True)",
        LAUNCHER, SUMMARY, ZIP])
    return f'''# Auto-generated by kaggle/make_notebook.py --colab. Run: colab exec -s <session> -f <this file>
import os, subprocess, sys
WORK = "/content/lejepa_work"
SRCS = {srcs!r}
for fn, txt in SRCS.items():
    p = os.path.join(WORK, "src", "lejepa_mini", fn)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, "w", encoding="utf-8").write(txt)
runner = os.path.join(WORK, "run_queue_{name}.py")
open(runner, "w", encoding="utf-8").write({runner!r})
log = open(os.path.join(WORK, "queue_{name}.log"), "a")
proc = subprocess.Popen([sys.executable, "-u", runner], cwd=WORK, stdout=log, stderr=subprocess.STDOUT,
                        start_new_session=True)
print("queue {name} started, pid", proc.pid, "log", log.name)
'''


def main():
    from lejepa_mini import configs

    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--runs", default="")
    p.add_argument("--prefix", default=None)
    p.add_argument("--set", action="append", default=[], help="forwarded as --set to every run")
    p.add_argument("--user", default="pnk123456", help="Kaggle username for kernel-metadata.json")
    p.add_argument("--colab", action="store_true", help="also write kaggle/colab/<name>_launch.py for `colab exec`")
    a = p.parse_args()
    runs = [r for r in a.runs.split(",") if r] or configs.list_runs(a.prefix or "\0")
    for r in runs:
        configs.get(r)  # validate names
    extra = [x for s in a.set for x in ("--set", s)]
    if a.colab:
        cdir = os.path.join(ROOT, "kaggle", "colab")
        os.makedirs(cdir, exist_ok=True)
        cpath = os.path.join(cdir, f"{a.name}_launch.py")
        with open(cpath, "w", encoding="utf-8") as f:
            f.write(colab_launcher(a.name, runs, extra))
        print("colab launcher:", cpath)
    nb = build(a.name, runs, extra)
    out = os.path.join(ROOT, "kaggle", f"{a.name}.ipynb")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    print("wrote", out, "with", len(runs), "runs:", runs)

    # push folder for `kaggle kernels push -p kaggle/push/<name> --accelerator NvidiaTeslaT4`
    push = os.path.join(ROOT, "kaggle", "push", a.name)
    os.makedirs(push, exist_ok=True)
    with open(os.path.join(push, f"{a.name}.ipynb"), "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    slug = "lejepa-mini-" + a.name.replace("_", "-").lower()
    meta = {"id": f"{a.user}/{slug}", "title": slug, "code_file": f"{a.name}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "machine_shape": "NvidiaTeslaT4", "competition_sources": [], "kernel_sources": [],
            "dataset_sources": KAGGLE_DATASETS}
    with open(os.path.join(push, "kernel-metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("push folder:", push, "id:", meta["id"])


if __name__ == "__main__":
    main()
