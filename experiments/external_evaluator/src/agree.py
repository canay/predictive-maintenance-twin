"""Three programs of the running machine on 20,000 components of the first batch: total cost, calendar time, and operating time. Plan, Section 6.

    python agree.py                       writes ../results/agree.json
"""
import json
from pathlib import Path

import external as ex
import third_machine as third
from machine import run_ordering, run_replacement
from plain_machine import Machine

HERE = Path(__file__).resolve().parents[1]


def main(n=20_000):
    config, Simulator, Replacement, Ordering = ex.load()
    life, mu, _ = ex.sample(Simulator, config, 2026123001, 100_000)
    life, mu = life[:n], mu[:n]
    a, b, rows = Replacement(cf=dict(config)), Ordering(cf=dict(config)), []
    for ratio in (0.01, 0.1, 0.9):
        a.S.cf["c_p"], b.S.cf["c_inv"] = ratio * 100, ratio
        ra, rb = a.S.rh_ectr(fun="rdoa"), b.S.oh_ectr(fun="odoa")
        for name, rule in (("rh1", a.rh1), ("doa", lambda m: a.rdoa(m, ectr=ra)), ("first", lambda m: a.rh1_opt(m, p_thres=-1.0)), ("never", lambda m: a.rh1_opt(m, p_thres=1.0))):
            act = ex.decisions(rule, mu)
            c, t = run_replacement(life, act, ex.STEP, ratio * 100, 100.0)
            q = Machine(life, act, ex.STEP, cost_planned=ratio * 100, cost_failure=100.0).run()
            rows.append(("replacement", ratio, name, [(c.sum(), t.sum(), t.sum()), (q["cost"], q["time"], q["up"]), third.replacement(life.tolist(), act.tolist(), ex.STEP, ratio * 100, 100.0)]))
        for name, rule in (("oh1", b.oh1), ("doa", lambda m: b.odoa(m, ectratio=rb)), ("first", lambda m: b.oh1_opt(m, p_thres=-1.0)), ("never", lambda m: b.oh1_opt(m, p_thres=1.0))):
            act = ex.decisions(rule, mu)
            c, t, _, _ = run_ordering(life, act, ex.STEP, ex.LEAD, ratio, 1.0)
            q = Machine(life, act, ex.STEP, ex.LEAD, cost_stock=ratio, cost_down=1.0).run()
            rows.append(("ordering", ratio, name, [(c.sum(), t.sum(), life.sum()), (q["cost"], q["time"], q["up"]), third.ordering(life.tolist(), act.tolist(), ex.STEP, ex.LEAD, ratio, 1.0)]))
    worst = max(abs(v[k] / r[3][0][k] - 1) for r in rows for v in r[3][1:] for k in range(3))
    out = {"components": n, "cases": len(rows), "programs": 3, "largest_relative_difference": float(worst), "agree": bool(worst <= 1e-9)}
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results/agree.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    print(out)


if __name__ == "__main__":
    main()
