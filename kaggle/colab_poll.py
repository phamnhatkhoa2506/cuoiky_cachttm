"""Watch a queue started by kaggle/colab/<name>_launch.py on a Colab session.

Every --every seconds: run a tiny `colab exec` (also keeps the runtime from idling out), print new
'start/finished' lines, and whenever a run has finished, zip results/runs (no checkpoints) on the VM and
download it to results/dl_<name>/ -- so a reclaimed VM loses at most the run in progress.
When the queue prints 'download:', fetch the final zip and `colab stop` the session.
While running it asks Windows not to sleep (SetThreadExecutionState; reverts when this process exits).

    python kaggle/colab_poll.py --name h2_sweep_ext [--session lejepa] [--every 300]
"""
from __future__ import annotations

import argparse
import ctypes
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")

PROBE = r'''
import os, re, shutil
W = "/content/lejepa_work"; N = {name!r}
txt = open(os.path.join(W, f"queue_{{N}}.log"), errors="replace").read().replace("\r", "\n")
lines = [l for l in txt.splitlines() if l.strip() and "%|" not in l]
fin = sorted(set(re.findall(r"finished (\S+)", txt)))
print("FINISHED", ",".join(fin))
print("DONE" if "download:" in txt else "RUNNING")
print("\n".join(lines[-3:]))
if fin:
    st = os.path.join(W, "snap"); shutil.rmtree(st, ignore_errors=True)
    shutil.copytree(os.path.join(W, "results", "runs"), os.path.join(st, "runs"),
                    ignore=shutil.ignore_patterns("ckpt*.pt", "*.tmp", "log_dl.jsonl", "ckpt_dl.mtime"))
    shutil.make_archive(os.path.join(W, f"partial_{{N}}"), "zip", st)
    print("SNAPSHOT ok")
# resume checkpoints: copy a finished ckpt.pt (+ log truncated to its epoch) so the laptop can fetch it
import glob, time as _t, json as _j
for c in glob.glob(os.path.join(W, "results", "runs", "*", "ckpt.pt")):
    d = os.path.dirname(c); mt = int(os.path.getmtime(c)); tag = os.path.join(d, "ckpt_dl.mtime")
    if _t.time() - mt > 30 and (not os.path.exists(tag) or open(tag).read() != str(mt)):
        import torch
        ep = torch.load(c, map_location="cpu", weights_only=False)["epoch"]
        shutil.copy2(c, os.path.join(d, "ckpt_dl.pt"))
        rows = [l for l in open(os.path.join(d, "log.jsonl")) if l.strip() and _j.loads(l)["epoch"] <= ep]
        open(os.path.join(d, "log_dl.jsonl"), "w").writelines(rows)
        open(tag, "w").write(str(mt))
    if os.path.exists(tag):
        print("CKPT", os.path.basename(d), open(tag).read())
'''


ACC_ARGS: list[str] = ["--auth", "oauth2"]  # global colab flags; acc1 = keyring OAuth (default account)


def use_account(acc: str):
    """acc1 = keyring OAuth; accN = ADC credential + own session file under ~/.colab-accs/accN (see the
    colab-multi-account skill). Global flags must precede the subcommand."""
    global ACC_ARGS
    if acc == "acc1":
        ACC_ARGS = ["--auth", "oauth2"]
        ENV.pop("GOOGLE_APPLICATION_CREDENTIALS", None)
        return
    base = os.path.join(os.path.expanduser("~"), ".colab-accs", acc)
    cred = os.path.join(base, "gcloud", "application_default_credentials.json")
    if not os.path.exists(cred):
        sys.exit(f"no credential for {acc} under {base}")
    ENV["GOOGLE_APPLICATION_CREDENTIALS"] = cred
    ACC_ARGS = ["--auth", "adc", "--config", os.path.join(base, "sessions.json")]


def colab(*args, stdin=None, timeout=600):
    r = subprocess.run(["colab", *ACC_ARGS, *args], input=stdin, capture_output=True, text=True, env=ENV,
                       encoding="utf-8", errors="replace", timeout=timeout)
    return r.returncode, r.stdout + r.stderr


def keep_awake():
    if sys.platform == "win32":  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


REMOTE_RUNS = "/content/lejepa_work/results/runs"


def _clean(o: str) -> str:
    return " ".join(l for l in o.splitlines() if l.strip() and "new version" not in l and "colab update" not in l
                    and "silence this" not in l)[-250:]


def fetch_ckpt(session, run, mt, have_ck, stamp):
    """Download the VM's latest finished checkpoint of `run` to results/resume/<run>/ (atomic replace)."""
    rd = os.path.join(ROOT, "results", "resume", run)
    os.makedirs(rd, exist_ok=True)
    parts = {"ckpt_dl.pt": "ckpt.pt", "log_dl.jsonl": "log.jsonl"}
    ok = True
    for rem, loc in parts.items():
        try:
            code, o = colab("download", "-s", session, f"{REMOTE_RUNS}/{run}/{rem}", os.path.join(rd, loc + ".part"),
                            timeout=1500)
        except subprocess.TimeoutExpired:
            code, o = 1, "timeout"
        ok &= code == 0 and os.path.exists(os.path.join(rd, loc + ".part")) and os.path.getsize(os.path.join(rd, loc + ".part")) > 0
    if ok:
        for loc in parts.values():
            os.replace(os.path.join(rd, loc + ".part"), os.path.join(rd, loc))
        have_ck[run] = mt
        n = sum(1 for _ in open(os.path.join(rd, "log.jsonl")))
        print(stamp, f"checkpoint {run} saved locally (epochs logged: {n})", flush=True)
    else:
        print(stamp, f"checkpoint {run} download failed", flush=True)


def upload_chunked(session, local, remote, chunk=40 * 2**20, tries=3):
    """`colab upload` drops the connection on ~200 MB files: send <=40 MB parts, join + size-check on the VM."""
    size = os.path.getsize(local)
    pdir = os.path.join(os.path.dirname(local), "parts")
    os.makedirs(pdir, exist_ok=True)
    names = []
    with open(local, "rb") as f:
        i = 0
        while True:
            b = f.read(chunk)
            if not b:
                break
            pn = os.path.join(pdir, f"{os.path.basename(local)}.{i:03d}")
            open(pn, "wb").write(b)
            names.append(pn)
            i += 1
    ok = True
    for pn in names:
        for t in range(tries):
            try:
                code, out = colab("upload", "-s", session, pn, f"{remote}.part.{pn[-3:]}", timeout=900)
            except subprocess.TimeoutExpired:
                code, out = 1, "timeout"
            if code == 0:
                break
            time.sleep(10)
        print(time.strftime("%H:%M"), "upload", os.path.basename(pn), code, "" if code == 0 else _clean(out)[-120:],
              flush=True)
        ok &= code == 0
        if not ok:
            break
    for pn in names:
        os.remove(pn)
    if not ok:
        return False
    join = (f"import glob, os\nps = sorted(glob.glob({remote!r} + '.part.*'))\n"
            f"with open({remote!r}, 'wb') as o:\n    [o.write(open(p, 'rb').read()) for p in ps]\n"
            f"[os.remove(p) for p in ps]\nprint('JOINED', os.path.getsize({remote!r}))")
    code, out = colab("exec", "-s", session, stdin=join, timeout=300)
    good = f"JOINED {size}" in out
    print(time.strftime("%H:%M"), "joined", os.path.basename(local), "OK" if good else f"size mismatch: {_clean(out)}",
          flush=True)
    return good


def launch(a):
    """New T4 session -> (optional) upload resume files -> start the queue. Exits non-zero on failure."""
    code, out = colab("new", "-s", a.session, "--gpu", "T4", timeout=600)
    print(time.strftime("%H:%M"), "new:", code, _clean(out), flush=True)
    if code != 0:
        sys.exit(4)
    rd = os.path.join(ROOT, "results", "resume", a.run) if a.run else ""
    if rd and os.path.exists(os.path.join(rd, "ckpt.pt")):
        remote = f"{REMOTE_RUNS}/{a.run}"
        colab("exec", "-s", a.session, stdin=f"import os; os.makedirs({remote!r}, exist_ok=True)")
        for fn in ("ckpt.pt", "log.jsonl"):
            if not upload_chunked(a.session, os.path.join(rd, fn), f"{remote}/{fn}"):
                sys.exit(4)
    for attempt in range(3):  # the first exec on a fresh VM sometimes dies with a closed WebSocket or hangs
        try:
            code, out = colab("exec", "-s", a.session, "-f", os.path.join(ROOT, "kaggle", "colab", f"{a.name}_launch.py"),
                              timeout=300)
        except subprocess.TimeoutExpired:
            code, out = 1, "exec timeout"
        print(time.strftime("%H:%M"), f"launch (try {attempt + 1}):", code, _clean(out), flush=True)
        if code == 0 and "started" in out:
            return
        time.sleep(30)
        try:  # did the failed exec start the queue anyway? (avoid launching it twice)
            _, chk = colab("exec", "-s", a.session, timeout=120,
                           stdin=f"import os; print('QLOG', os.path.exists('/content/lejepa_work/queue_{a.name}.log'))")
        except subprocess.TimeoutExpired:
            chk = ""
        if "QLOG True" in chk:
            print(time.strftime("%H:%M"), "queue log exists -> queue already started", flush=True)
            return
    sys.exit(4)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # colab CLI output may contain box-drawing chars
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--session", default="lejepa")
    p.add_argument("--every", type=int, default=300)
    p.add_argument("--no-stop", action="store_true")
    p.add_argument("--account", default="acc1", help="acc1 (keyring OAuth) or accN under ~/.colab-accs")
    p.add_argument("--launch", action="store_true",
                   help="create the T4 session, upload results/resume/<run>/ if present, start kaggle/colab/<name>_launch.py")
    p.add_argument("--run", default="", help="run to resume with --launch (single-run queues)")
    a = p.parse_args()
    use_account(a.account)
    dst = os.path.join(ROOT, "results", f"dl_{a.name}")
    os.makedirs(dst, exist_ok=True)
    keep_awake()
    if a.launch:
        launch(a)
    have = ""
    have_ck: dict[str, str] = {}
    while True:
        try:
            code, out = colab("exec", "-s", a.session, stdin=PROBE.format(name=a.name))
        except subprocess.TimeoutExpired:
            print(time.strftime("%H:%M"), "exec timeout, retrying", flush=True)
            time.sleep(60)
            continue
        stamp = time.strftime("%H:%M")
        if "not found" in out.lower() and "FINISHED" not in out:
            print(stamp, "SESSION LOST:", out.strip()[-300:], flush=True)
            sys.exit(2)
        fin = next((l[len("FINISHED"):].strip() for l in out.splitlines() if l.startswith("FINISHED")), "")
        shown = [l for l in out.strip().splitlines() if not l.startswith("CKPT ")]
        print(stamp, "finished:", fin or "-", "|", " / ".join(shown[-3:])[:300], flush=True)
        for l in out.splitlines():
            if l.startswith("CKPT ") and len(l.split()) == 3:
                _, run, mt = l.split()
                if run in fin.split(",") or have_ck.get(run) == mt:
                    continue
                fetch_ckpt(a.session, run, mt, have_ck, stamp)
        done = any(l.strip() == "DONE" for l in out.splitlines())
        if fin and fin != have and "SNAPSHOT ok" in out:
            code, o2 = colab("download", "-s", a.session, f"/content/lejepa_work/partial_{a.name}.zip",
                             os.path.join(dst, f"partial_{a.name}.zip"))
            print(stamp, "snapshot downloaded" if code == 0 else f"snapshot download failed: {o2[-200:]}", flush=True)
            if code == 0:
                have = fin
        if done:
            code, o2 = colab("download", "-s", a.session, f"/content/lejepa_work/results_{a.name}.zip",
                             os.path.join(dst, f"results_{a.name}.zip"))
            print(stamp, "final zip", "downloaded" if code == 0 else f"FAILED {o2[-200:]}", flush=True)
            if code == 0 and not a.no_stop:
                print(colab("stop", "-s", a.session)[1].strip()[-200:], flush=True)
            sys.exit(0 if code == 0 else 1)
        time.sleep(a.every)


if __name__ == "__main__":
    main()
