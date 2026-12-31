"""Results of the external test from the raw sums. Plan: plans/3_external_evaluator.md.

    python analyze_external.py            reads ../raw, writes ../results/external.json
"""
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.stats import norm

HERE = Path(__file__).resolve().parents[1]
STEP, LEAD, MEAN, SD, LIMIT = 10.0, 11.0, 225.0, 40.0, 1.0        # LIMIT in percent
KEYS = ("cost_program", "time_program", "cost_machine", "time_machine")


def jack(f, k):
    """Value over all batches and its standard error by leaving out one batch at a time."""
    keep = np.ones(k, bool)
    whole, left = f(keep), []
    for i in range(k):
        keep[i] = False
        left.append(f(keep))
        keep[i] = True
    left = np.array(left)
    return float(whole), float(np.sqrt((k - 1) / k * ((left - left.mean()) ** 2).sum()))


def arrays(rows, *names):
    return [np.array([r[n] for r in rows], float) for n in names]


def rates(rows):
    cp, tp, cm, tm = arrays(rows, *KEYS)
    k = len(rows)
    program = jack(lambda m: cp[m].sum() / tp[m].sum(), k)
    record = jack(lambda m: cm[m].sum() / tm[m].sum(), k)
    gap = jack(lambda m: 100 * (cp[m].sum() / tp[m].sum() / (cm[m].sum() / tm[m].sum()) - 1), k)
    return {"program": program[0], "program_se": program[1], "record": record[0], "record_se": record[1], "gap_percent": gap[0], "gap_se": gap[1]}


def expected_wait():
    """Mean waiting time if no order is placed before the failure: the next decision time after the failure plus the lead time. Lives above STEP."""
    total = sum(quad(lambda x: ((k + 1) * STEP + LEAD - x) * norm.pdf(x, MEAN, SD), k * STEP, (k + 1) * STEP, epsabs=1e-13)[0] for k in range(1, 80))
    life = quad(lambda x: x * norm.pdf(x, MEAN, SD), STEP, MEAN + 15 * SD, points=[MEAN], epsabs=1e-11)[0]
    mass = 1 - norm.cdf(STEP, MEAN, SD)
    return total / mass, life / mass


def main():
    B, F = ([json.loads(p.read_text(encoding="utf-8")) for p in sorted((HERE / "raw").glob(f"{s}_*.json"))] for s in ("batch", "fresh"))
    assert len(B) == len(F) == 10
    ratios, n = list(B[0]["ordering"]), sum(b["n"] for b in B)
    out = {"components": n, "excluded": sum(b["excluded"] for b in B + F), "too_short_for_foresight": sum(b["too_short_for_foresight"] for b in B), "fresh_components": sum(b["n"] for b in F), "ratios": ratios, "decision": {}, "metric": {}, "order": {}}
    for part in ("replacement", "ordering"):
        table, gaps, cost_diff, time_diff, compared, identity = {}, [], 0, 0, 0, 0.0
        for ratio in ratios:
            row = {}
            for name in [k for k in B[0][part][ratio] if k != "perfect"]:
                rows = [b[part][ratio][name] for b in B]
                assert all(abs(r["value_program"] - r["cost_program"] / r["time_program"]) < 1e-12 for r in rows)
                row[name] = rates(rows)
                if part == "ordering":
                    down, life = sum(r["down"] for r in rows), sum(b["life"] for b in B)
                    row[name] |= {"mean_wait": down / n, "share_waiting": sum(r["waited"] for r in rows) / n, "wait_over_life_percent": 100 * down / life}
                    identity = max(identity, abs(row[name]["gap_percent"] - 100 * down / life))
                gaps.append((abs(row[name]["gap_percent"]), ratio, name))
                cost_diff, time_diff, compared = cost_diff + sum(r["differ_cost"] for r in rows), time_diff + sum(r["differ_time"] for r in rows), compared + n
            rows = [b[part][ratio]["perfect"] for b in B]
            if part == "ordering":
                row["perfect"] = rates(rows)
                cost_diff += sum(r["differ_cost"] for r in rows)
            else:
                row["perfect"] = {"program": sum(r["cost_program"] for r in rows) / sum(r["time_program"] for r in rows)}
            table[ratio] = row
        first, order = "rh1" if part == "replacement" else "oh1", {}
        for ratio in ratios:                                    # which default policy is cheaper, under both accounts, with paired batches
            a, d = (arrays([b[part][ratio][x] for b in B], *KEYS) for x in (first, "doa"))
            order[ratio] = [jack(lambda m, s=s: 100 * (a[s][m].sum() / a[s + 1][m].sum() / (d[s][m].sum() / d[s + 1][m].sum()) - 1), len(B)) for s in (0, 2)]
        out["order"][part] = order
        out["decision"][part] = {"agrees": bool(max(gaps)[0] <= LIMIT), "largest_gap": max(gaps), "cells_above_limit": sum(g[0] > LIMIT for g in gaps), "cells": len(gaps), "components_with_other_cost": cost_diff, "components_with_other_time": time_diff,
                                 "components_compared": compared, "largest_difference_from_identity": identity, "order_changes": [r for r in ratios if order[r][0][0] * order[r][1][0] < 0], "table": table}
        out["metric"][part] = {r: {x: [100 * (table[r][x][k] / table[r]["perfect"][k] - 1) for k in (("program", "record") if part == "ordering" else ("program",))] for x in (first, "doa")} for r in ratios}
    grid = list(B[0]["threshold"])
    S, D, SF, DF = (np.array([[b["threshold"][p][k] for p in grid] for b in X]) for X, k in ((B, "stock"), (B, "down"), (F, "stock"), (F, "down")))
    L, LF = (np.array([b["life"] for b in X]) for X in (B, F))
    best = {}
    for ratio in ratios:                                        # chosen on the first set, judged on the second set by the record of the machine
        q = float(ratio)
        cost = q * S.sum(0) + D.sum(0)
        i, j = int((cost / L.sum()).argmin()), int((cost / (L.sum() + D.sum(0))).argmin())
        loss = jack(lambda m: 100 * ((q * SF[m, i].sum() + DF[m, i].sum()) / (LF[m].sum() + DF[m, i].sum()) / ((q * SF[m, j].sum() + DF[m, j].sum()) / (LF[m].sum() + DF[m, j].sum())) - 1), len(F))
        best[ratio] = {"program": float(grid[i]), "record": float(grid[j]), "gap_at_choice_percent": float(100 * D[:, i].sum() / L.sum()), "loss_percent": loss[0], "loss_se": loss[1]}
    out["thresholds"] = best
    w, life = expected_wait()
    never = out["decision"]["ordering"]["table"]["0.1"]["never"]
    out["exact_never"] = {"mean_wait": w, "mean_life": life, "program": w / life, "record": w / (life + w), "gap_percent": 100 * w / life, "simulated": {k: never[k] for k in ("mean_wait", "program", "record", "gap_percent", "gap_se")}}
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results/external.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    for part, d in out["decision"].items():
        print(part, {k: v for k, v in d.items() if k != "table"})
    print("exact, never order before the failure:", out["exact_never"])
    print("thresholds", {k: (v["program"], v["record"], round(v["gap_at_choice_percent"], 2), round(v["loss_percent"], 4)) for k, v in best.items()})


if __name__ == "__main__":
    main()
