"""Watch the H3 synthetic job (experiments/h3_synthetic.py --parts BC) on Colab session 'h3syn'.

Pings every 5 min (keeps the VM busy and Windows awake). When run.log shows ALLDONE, downloads
h3_B.json, h3_C.json and run.log to results/synthetic_colab/ and stops the session ONLY if every
file arrived and is non-empty. colab is called from Python, so Git Bash cannot rewrite /content paths.

    python kaggle/colab_watch_h3syn.py
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from colab_poll import ROOT, colab, keep_awake  # noqa: E402

S = "h3syn"
REMOTE = "/content/h3syn"
FILES = {"results/synthetic/h3_B.json": "h3_B.json", "results/synthetic/h3_C.json": "h3_C.json", "run.log": "run.log"}


def main():
    dst = os.path.join(ROOT, "results", "synthetic_colab")
    os.makedirs(dst, exist_ok=True)
    keep_awake()
    while True:
        try:
            code, out = colab("exec", "-s", S, stdin=f'print(open("{REMOTE}/run.log").read()[-300:])', timeout=300)
        except Exception as e:  # timeout etc.
            print(time.strftime("%H:%M"), "exec error, retrying:", e, flush=True)
            time.sleep(60)
            continue
        tail = [l for l in out.strip().splitlines() if l.strip() and not l.startswith("[colab]")][-2:]
        print(time.strftime("%H:%M"), " / ".join(tail)[:250], flush=True)
        if "session" in out.lower() and "not found" in out.lower():
            print("SESSION LOST", flush=True)
            sys.exit(2)
        if "Traceback" in out:
            print("JOB ERROR - session left running for inspection", flush=True)
            sys.exit(3)
        if "ALLDONE" in out:
            break
        time.sleep(300)
    ok = True
    for rem, loc in FILES.items():
        p = os.path.join(dst, loc)
        code, o2 = colab("download", "-s", S, f"{REMOTE}/{rem}", p)
        good = code == 0 and os.path.exists(p) and os.path.getsize(p) > 0
        print(loc, "OK" if good else f"FAILED {o2.strip()[-200:]}", flush=True)
        ok &= good
    if ok:
        print(colab("stop", "-s", S)[1].strip()[-120:], flush=True)
    else:
        print("downloads incomplete - session NOT stopped", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
