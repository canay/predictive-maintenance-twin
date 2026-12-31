"""A spare that arrives exactly at the failure. Added after the freeze, because the case with this name in boundaries.py orders too early to reach the boundary.

    python arrival.py                     writes ../results/arrival.json

With exact predictions and a threshold of 0.7 the policy orders 20 and 40 time units after the installation, and the spares arrive after 31 and 51, the two lives.
"""
import json
from pathlib import Path

import numpy as np

import external as ex
from boundaries import predictions
from machine import run_ordering
from plain_machine import Machine

HERE = Path(__file__).resolve().parents[1]


def main():
    config, _, _, Ordering = ex.load()
    b, life = Ordering(cf=dict(config)), np.array([31.0, 51.0])
    mu = predictions(life)
    act = ex.decisions(lambda m: b.oh1_opt(m, p_thres=0.7), mu)
    ordered = [(int(np.argmax(a)) + 1) * ex.STEP for a in act]
    assert [t + ex.LEAD for t in ordered] == life.tolist(), ordered
    cost, cycle, stock, down = run_ordering(life, act, ex.STEP, ex.LEAD, 0.1, 1.0)
    q = Machine(life, act, ex.STEP, ex.LEAD, cost_stock=0.1, cost_down=1.0).run()
    with ex.silent():
        c, t, _, _ = b.eval_oh(fun="oh1_opt", tfs=life, muks=mu, par=0.7)
    out = {"life": life.tolist(), "ordered_at": ordered, "program": [c.tolist(), t.tolist()], "machine": [cost.tolist(), cycle.tolist()], "stock_and_waiting": [stock.tolist(), down.tolist()], "queue_of_events": q}
    out["same"] = bool(np.array_equal(c, cost) and np.array_equal(t, cycle) and q["cost"] == cost.sum() and q["time"] == cycle.sum())
    (HERE / "results/arrival.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
