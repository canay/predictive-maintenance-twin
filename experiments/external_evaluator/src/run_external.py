"""The two evaluators of the external program against a machine that runs on. Plan: plans/3_external_evaluator.md.

    python run_external.py BATCH [FRESH]        one batch of components, raw sums to ../raw
    FRESH = 1: second set of components, on which the thresholds chosen on the first set are judged
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

import external as ex
from machine import run_ordering, run_replacement

OUT = Path(__file__).resolve().parents[1] / "raw"
N = 100_000
FIRST, NEVER = -1.0, 1.0                                        # thresholds on a probability: act at the first decision time, never act
GRID = np.round(np.arange(1, 100) / 100, 2)
SHORTEST = 21.0                                                 # the order with perfect foresight exists only for longer lives


def compare(c, t, cost, cycle):
    """Sums of both accounts and the number of components in which they differ."""
    return {"cost_program": float(c.sum()), "time_program": float(t.sum()), "cost_machine": float(cost.sum()), "time_machine": float(cycle.sum()),
            "differ_cost": int((np.abs(c - cost) > 1e-6).sum()), "differ_time": int((np.abs(t - cycle) > 1e-6).sum()), "largest_time_gap": float(np.abs(t - cycle).max())}


def perfect_orders(life, ratio):
    """Orders with perfect foresight, Eq. (6) of the article: the cheaper one of the two decision times around the ideal order."""
    before = np.floor((life - ex.LEAD) / ex.STEP) * ex.STEP
    stock, down = life - before - ex.LEAD, before + ex.STEP + ex.LEAD - life
    late = down < ratio * stock
    return np.where(late, down, ratio * stock), np.where(late, before + ex.STEP + ex.LEAD, life)


def main(batch, fresh):
    start = time.time()
    config, Simulator, Replacement, Ordering = ex.load()
    seed = (2026123100 if fresh else 2026123000) + batch
    life, mu, early = ex.sample(Simulator, config, seed, N)
    n = life.size
    long_enough = life > SHORTEST
    r = {"batch": batch, "fresh": fresh, "seed": seed, "n": n, "excluded": early, "too_short_for_foresight": int((~long_enough).sum()), "life": float(life.sum()), "external": ex.hashes() if batch == 1 else None,
         "replacement": {}, "ordering": {}, "threshold": {}}
    for ratio in ([] if fresh else ex.RATIOS):
        key = f"{ratio:g}"
        a = Replacement(cf=dict(config))
        a.S.cf["c_p"] = ratio * a.S.cf["c_c"]
        cp, cc = a.S.cf["c_p"], float(a.S.cf["c_c"])
        rate = a.S.rh_ectr(fun="rdoa")
        rows = {}
        for name, fun, par, rule in (("rh1", "rh1", None, a.rh1), ("doa", "rdoa", rate, lambda m: a.rdoa(m, ectr=rate)), ("first", "rh1_opt", FIRST, lambda m: a.rh1_opt(m, p_thres=FIRST)), ("never", "rh1_opt", NEVER, lambda m: a.rh1_opt(m, p_thres=NEVER))):
            act = ex.decisions(rule, mu)
            cost, cycle = run_replacement(life, act, ex.STEP, cp, cc)
            with ex.silent():
                c, t, value, _ = a.eval_rh(fun=fun, tfs=life, muks=mu, par=par)
            rows[name] = compare(c, t, cost, cycle) | {"value_program": float(value)}
        with ex.silent():
            c, t, value, _ = a.r_opt_pol(tfs=life)
        rows["perfect"] = {"value_program": float(value), "cost_program": float(c.sum()), "time_program": float(t.sum())}
        r["replacement"][key] = rows

        b = Ordering(cf=dict(config))
        b.S.cf["c_inv"] = ratio * b.S.cf["c_unav"]
        ci, cu = b.S.cf["c_inv"], float(b.S.cf["c_unav"])
        rate_o = b.S.oh_ectr(fun="odoa")
        rows = {}
        for name, fun, par, rule in (("oh1", "oh1", None, b.oh1), ("doa", "odoa", rate_o, lambda m: b.odoa(m, ectratio=rate_o)), ("first", "oh1_opt", FIRST, lambda m: b.oh1_opt(m, p_thres=FIRST)), ("never", "oh1_opt", NEVER, lambda m: b.oh1_opt(m, p_thres=NEVER))):
            act = ex.decisions(rule, mu)
            cost, cycle, stock, down = run_ordering(life, act, ex.STEP, ex.LEAD, ci, cu)
            with ex.silent():
                c, t, value, _ = b.eval_oh(fun=fun, tfs=life, muks=mu, par=par)
            rows[name] = compare(c, t, cost, cycle) | {"value_program": float(value), "stock": float(stock.sum()), "down": float(down.sum()), "waited": int((down > 0).sum())}
        with ex.silent():
            c, t, value, _ = b.o_opt_pol(tfs=life[long_enough])
        cost, cycle = perfect_orders(life[long_enough], ratio)
        rows["perfect"] = compare(c, t, cost, cycle) | {"value_program": float(value)}
        r["ordering"][key] = rows
    b = Ordering(cf=dict(config))                               # simple ordering policy at 99 thresholds; its orders do not depend on the cost ratio
    for p in GRID:
        act = ex.decisions(lambda m: b.oh1_opt(m, p_thres=p), mu)
        _, cycle, stock, down = run_ordering(life, act, ex.STEP, ex.LEAD, 1.0, 1.0)
        r["threshold"][f"{p:.2f}"] = {"stock": float(stock.sum()), "down": float(down.sum()), "time_machine": float(cycle.sum())}
    r["seconds"] = round(time.time() - start, 1)
    OUT.mkdir(exist_ok=True)
    f = OUT / f"{'fresh' if fresh else 'batch'}_{batch:02d}.json"
    f.write_text(json.dumps(r, indent=1), encoding="utf-8", newline="\n")
    print(f.name, n, "components,", r["seconds"], "s")


if __name__ == "__main__":
    main(int(sys.argv[1]), len(sys.argv) > 2 and sys.argv[2] == "1")
