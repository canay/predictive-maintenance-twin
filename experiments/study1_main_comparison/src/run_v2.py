"""Replicates of protocol V2: the program of V1 with new seeds. Selection and scoring with the renewal rule follow in renewal.py.

    python run_v2.py SCENARIO FIRST LAST+1
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[1]
V1 = ROOT / "experiments/study1_first_replicates"
sys.path.insert(0, str(V1 / "src"))
import run_r1 as R  # noqa: E402
import numpy as np  # noqa: E402

R.BASE = 2720000000

if __name__ == "__main__":
    s, first, last = (int(x) for x in sys.argv[1:4])
    q = 1.0 if s == 0 else json.loads((V1 / f"decision/scenario_{s}.json").read_text(encoding="utf-8"))["q"]
    ctx, d = R.context(), RUN / f"raw/scenario_{s}"
    d.mkdir(parents=True, exist_ok=True)
    for r in range(first, last):
        f, j = d / f"rep_{r:03d}.npz", d / f"rep_{r:03d}.json"
        if f.is_file() and j.is_file():
            continue
        t = time.perf_counter()
        arrays, info = R.replicate(s, r, q, ctx)
        tmp = d / f"rep_{r:03d}.tmp.npz"
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, f)
        info["npz_sha256"], info["base"] = R.sha256(f), R.BASE
        j.write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
        print(s, r, f"{time.perf_counter() - t:.0f}s", flush=True)
