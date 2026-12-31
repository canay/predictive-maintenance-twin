"""Item N14: zeros and rounding residues in the differences of Study 2, and the precision criterion with two critical values.

    python study2_counts.py        results/study2_counts.json
"""
import json
from pathlib import Path

import numpy as np

RUN = Path(__file__).resolve().parents[1]
SRC = RUN.parents[1] / "experiments/multi_component_repair"
cfg = json.loads((SRC / "config.lock.json").read_text(encoding="utf-8"))
dec = json.loads((SRC / "metrics/cal1_decision.json").read_text(encoding="utf-8"))


def find(o, word, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            if word in str(k).lower():
                yield f"{path}/{k}", v
            yield from find(v, word, f"{path}/{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from find(v, word, f"{path}/{i}")


out = {"differences": {}, "criterion": {}}
for cell in cfg["cells"]:
    with np.load(SRC / f"processed/validation_{cell}.npz", allow_pickle=False) as z:
        for c in ("counter", "risk", "action"):
            d = np.asarray(z[f"cost_{c}"], float) - np.asarray(z["cost_signed"], float)
            e = np.abs(d)
            out["differences"][f"{cell}:{c}"] = {"exact_zero": int((e == 0).sum()), "rounding_level": int(((e > 0) & (e < 1e-11)).sum()), "above": int((e >= 1e-11).sum()), "largest_rounding": float(e[e < 1e-11].max()),
                                                 "largest_group_of_equal_values_within_1e-12": int(max((np.abs(d - v) < 1e-12).sum() for v in np.unique(d))), "se": float(d.std(ddof=1) / np.sqrt(len(d)))}
for k, v in out["differences"].items():
    print(k, v)
print("--- decision file, keys that speak of precision, half width, sample size")
for w in ("precision", "half", "sample", "n_root", "power", "delta", "additiv", "threshold", "exclu"):
    for p, v in list(find(dec, w))[:14]:
        print(w, p, json.dumps(v)[:230])
(RUN / "results/study2_counts.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
