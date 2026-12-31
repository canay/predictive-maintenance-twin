"""Hand-made lives at the boundaries of the external program, and one check with the plain queue of events. Plan: plans/3_external_evaluator.md.

    python boundaries.py                  writes ../results/boundaries.json
"""
import json
from pathlib import Path

import numpy as np

import external as ex
from machine import run_ordering, run_replacement
from plain_machine import Machine

HERE = Path(__file__).resolve().parents[1]


def predictions(life):
    """Exact predictions: the logarithm of the true remaining life at every decision time before the failure."""
    steps = [np.log(x - np.arange(ex.STEP, x, ex.STEP)) for x in life]
    mu = np.full((len(life), max(map(len, steps))), np.nan)
    for i, s in enumerate(steps):
        mu[i, : len(s)] = s
    return mu


def main():
    config, Simulator, Replacement, Ordering = ex.load()
    a, b = Replacement(cf=dict(config)), Ordering(cf=dict(config))
    out = {"cases": {}}
    cases = {"failure one unit after a decision time": [31.0, 41.0], "failure just before a decision time": [39.999999, 49.999999], "failure exactly at a decision time": [40.0, 55.0], "spare arrives exactly at the failure": [31.0, 51.0]}
    for name, life in cases.items():
        life, row = np.array(life), {}
        mu = predictions(life)
        for part, agent, fun in (("replacement", a, "rh1_opt"), ("ordering", b, "oh1_opt")):
            for label, p in (("first", -1.0), ("never", 1.0)):
                rule = (lambda m: a.rh1_opt(m, p_thres=p)) if part == "replacement" else (lambda m: b.oh1_opt(m, p_thres=p))
                act = ex.decisions(rule, mu)
                if part == "replacement":
                    cost, cycle = run_replacement(life, act, ex.STEP, 10.0, 100.0)
                else:
                    cost, cycle, _, _ = run_ordering(life, act, ex.STEP, ex.LEAD, 0.1, 1.0)
                try:
                    with ex.silent():
                        c, t, _, _ = (a.eval_rh if part == "replacement" else b.eval_oh)(fun=fun, tfs=life, muks=mu, par=p)
                    row[f"{part}, {label}"] = {"program": [c.tolist(), t.tolist()], "machine": [cost.tolist(), cycle.tolist()]}
                except Exception as e:                          # noqa: BLE001 the message is the result
                    row[f"{part}, {label}"] = {"program": f"stops: {type(e).__name__}", "machine": [cost.tolist(), cycle.tolist()]}
        out["cases"][name] = row
    life, mu, _ = ex.sample(Simulator, config, 2026123001, 100_000)      # first batch of the experiment
    life, mu, gaps = life[:20_000], mu[:20_000], []
    for ratio in (0.01, 0.1, 0.9):
        a.S.cf["c_p"], b.S.cf["c_inv"] = ratio * 100, ratio
        ra, rb = a.S.rh_ectr(fun="rdoa"), b.S.oh_ectr(fun="odoa")
        for rule in (a.rh1, lambda m: a.rdoa(m, ectr=ra), lambda m: a.rh1_opt(m, p_thres=-1.0), lambda m: a.rh1_opt(m, p_thres=1.0)):
            act = ex.decisions(rule, mu)
            c, t = run_replacement(life, act, ex.STEP, ratio * 100, 100.0)
            q = Machine(life, act, ex.STEP, cost_planned=ratio * 100, cost_failure=100.0).run()
            gaps += [abs(q["cost"] / c.sum() - 1), abs(q["time"] / t.sum() - 1)]
        for rule in (b.oh1, lambda m: b.odoa(m, ectratio=rb), lambda m: b.oh1_opt(m, p_thres=-1.0), lambda m: b.oh1_opt(m, p_thres=1.0)):
            act = ex.decisions(rule, mu)
            c, t, s, d = run_ordering(life, act, ex.STEP, ex.LEAD, ratio, 1.0)
            q = Machine(life, act, ex.STEP, ex.LEAD, cost_stock=ratio, cost_down=1.0).run()
            gaps += [abs(q["cost"] / c.sum() - 1), abs(q["time"] / t.sum() - 1), abs(q["up"] / life.sum() - 1), abs(q["down"] - d.sum()) / t.sum()]
    out["second_program"] = {"components": 20_000, "comparisons": len(gaps), "largest_relative_difference": max(gaps)}
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results/boundaries.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=1)[:3800])


if __name__ == "__main__":
    main()
