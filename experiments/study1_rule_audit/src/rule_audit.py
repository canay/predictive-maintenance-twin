"""Which accounting rule gives the long-run cost of a machine? A test without learned models and without code of the study.

Machines run for a long time. Loads are drawn in every cycle from AI4I, shocks do not depend on the tool, a tool ends by wear or
overstrain, and a wear limit triggers replacement. The cost per cycle of the running machines is compared with the values that the
original rule and the corrected rule give for the same limit on separate episodes that end at the first failure.

    python rule_audit.py        prints a table, results/rule_audit.json
"""
import csv
import json
from pathlib import Path

import numpy as np

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[1]
rows = list(csv.DictReader(open(ROOT / "data/ai4i2020.csv", encoding="utf-8-sig")))
col = {k.split(" [")[0].lower(): k for k in rows[0]}
get = lambda k: np.array([float(r[col[k]]) for r in rows])  # noqa: E731
TQ, RPM, DT = get("torque"), get("rotational speed"), get("process temperature") - get("air temperature")
POWER = TQ * RPM * 2 * np.pi / 60
SHOCK = ((DT < 8.6) & (RPM < 1380)) | (POWER < 3500) | (POWER > 9000)
INC, THR, P = np.array([2.0, 3.0, 5.0]), np.array([11000.0, 12000.0, 13000.0]), 1.1


def closed(ty, limit, machines, cycles, rng, keep):
    """Running machines: replacements, failures by wear, shocks, cycles."""
    wear, end = np.zeros(machines), rng.uniform(200, 240, machines)
    n = np.zeros(3)
    for _ in range(cycles):
        j = rng.integers(0, len(TQ), machines)
        wear += INC[ty]
        worn = (wear >= end) | (wear * TQ[j] > THR[ty])
        shock = ~worn & (SHOCK[j] | (rng.random(machines) < 0.001))
        act = ~worn & ~shock & (wear >= limit)
        n += [act.sum(), worn.sum(), shock.sum()]
        new = worn | act | (shock & (not keep))
        wear[new] = 0.0
        end[new] = rng.uniform(200, 240, int(new.sum()))
    return n, machines * cycles


def episodes(ty, limit, count, rng):
    """Separate episodes up to the first failure: life, cause, cycle of the first trigger before the failure."""
    m = int(240 / INC[ty]) + 1
    w = INC[ty] * np.arange(1, m + 1)
    out = []
    for part in np.array_split(np.arange(count), max(1, count // 20000)):
        k = len(part)
        j = rng.integers(0, len(TQ), (k, m))
        worn = (w >= rng.uniform(200, 240, k)[:, None]) | (w * TQ[j] > THR[ty])
        shock = ~worn & (SHOCK[j] | (rng.random((k, m)) < 0.001))
        T = np.argmax(worn | shock, axis=1)                            # cycle of the failure, from 0
        out.append(np.column_stack([T, worn[np.arange(k), T]]))
    T, z = np.vstack(out).T
    a = np.ceil(limit / INC[ty]) - 1
    return T, z.astype(bool), np.where(a < T, a, -1)


if __name__ == "__main__":
    rng, out = np.random.default_rng(271700), []
    print("shock probability per cycle", SHOCK.mean() + (1 - SHOCK.mean()) * 0.001)
    for ty in (0, 1):
        for limit in (120.0, 150.0, 170.0, 190.0, 200.0, 1e9):
            T, z, a = episodes(ty, limit, 200000, rng)
            on = a >= 0
            row = {"type": "LMH"[ty], "limit": limit}
            for name, keep in (("closed_new_tool", False), ("closed_tool_stays", True)):
                n, c = closed(ty, limit, 4000, 1000, rng, keep)
                row[name] = {r: float((P * n[0] + (r + 0.5) * (n[1] + n[2])) / c) for r in (5, 10, 20)}
                row[name + "_shocks"] = float(n[2] / c)
            for name, good in (("corrected", on & z), ("original", on)):
                cyc = np.where(good, a + 1, T + 1).sum()
                row[name] = {r: float((P * on.sum() + (r + 0.5) * (~good).sum()) / cyc) for r in (5, 10, 20)}
                row[name + "_shocks"] = float((~good & ~z).sum() / cyc)
            out.append(row)
            f = lambda k: " ".join(f"{row[k][r]:.4f}" for r in (5, 10, 20))  # noqa: E731, B023
            print(row["type"], int(min(limit, 9999)), "| running", f("closed_new_tool"), "| original", f("original"), "| corrected", f("corrected"), "| tool stays", f("closed_tool_stays"),
                  "| shocks per 1000:", *(round(1000 * row[k + "_shocks"], 2) for k in ("closed_new_tool", "original", "corrected")), flush=True)
    (RUN / "results/rule_audit.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
