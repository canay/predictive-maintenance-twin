"""Share of the sum of squares carried by the largest one, two and five root differences of every study-2 contrast."""
import json
import sys
from pathlib import Path

import numpy as np

src = Path(sys.argv[1]) / "experiments/multi_component_repair"
cfg = json.loads((src / "config.lock.json").read_text(encoding="utf-8"))
out = {}
for cell in cfg["cells"]:
    with np.load(src / f"processed/validation_{cell}.npz", allow_pickle=False) as z:
        for c in ("counter", "risk", "action"):
            d = np.asarray(z[f"cost_{c}"], float) - np.asarray(z["cost_signed"], float)
            s = np.sort((d - d.mean()) ** 2)[::-1]
            out[f"{cell}:{c}"] = {"largest": float(s[0] / s.sum()), "two_largest": float(s[:2].sum() / s.sum()), "five_largest": float(s[:5].sum() / s.sum()), "zero_differences": int((d == 0).sum())}
            print(cell, c, {k: round(v, 3) for k, v in out[f"{cell}:{c}"].items()})
print("P(one given root absent from 100 draws) =", 0.99 ** 100)
Path(sys.argv[2]).write_text(json.dumps({"share_of_sum_of_squares": out, "probability_one_root_absent": 0.99 ** 100}, indent=1) + "\n", encoding="utf-8")
