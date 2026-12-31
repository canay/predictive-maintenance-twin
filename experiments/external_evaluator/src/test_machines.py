"""Both programs of the running machine on hand-made cases and on random numbers. The tested program is not used here.

    python test_machines.py
"""
import numpy as np

from machine import run_ordering, run_replacement
from plain_machine import Machine


def close(a, b):
    assert abs(a - b) <= 1e-9 * max(1.0, abs(a)), (a, b)


def hand():
    # life 25, decisions at 10 and 20, no action: failure at 25
    life, never = np.array([25.0]), np.zeros((1, 40), bool)
    c, t = run_replacement(life, never, 10.0, 10.0, 100.0)
    assert (c[0], t[0]) == (100.0, 25.0)
    second = never.copy()
    second[0, 1] = True
    c, t = run_replacement(life, second, 10.0, 10.0, 100.0)
    assert (c[0], t[0]) == (10.0, 20.0)
    # order after the failure: next decision at 30, spare at 41, 16 time units without a machine
    c, t, s, d = run_ordering(life, never, 10.0, 11.0, 0.1, 1.0)
    assert (c[0], t[0], s[0], d[0]) == (16.0, 41.0, 0.0, 16.0)
    # order at 10: spare at 21, 4 time units in stock, next component at 25
    first = never.copy()
    first[0, 0] = True
    c, t, s, d = run_ordering(life, first, 10.0, 11.0, 0.1, 1.0)
    assert abs(c[0] - 0.4) < 1e-12 and (t[0], s[0], d[0]) == (25.0, 4.0, 0.0)
    # order at 20: spare at 31, 6 time units without a machine
    c, t, s, d = run_ordering(life, second, 10.0, 11.0, 0.1, 1.0)
    assert (c[0], t[0], s[0], d[0]) == (6.0, 31.0, 0.0, 6.0)


def random_cases(n=3000):
    rng = np.random.default_rng(1)
    for share in (0.0, 0.02, 0.1, 0.5, 1.0):
        life = rng.uniform(12.0, 330.0, n)
        act = rng.random((n, 40)) < share
        c, t = run_replacement(life, act, 10.0, 10.0, 100.0)
        r = Machine(life, act, 10.0, cost_planned=10.0, cost_failure=100.0).run()
        assert r["components"] == n and r["down"] == 0.0
        close(c.sum(), r["cost"])
        close(t.sum(), r["time"])
        for lead in (11.0, 20.0, 4.0):
            c, t, s, d = run_ordering(life, act, 10.0, lead, 0.1, 1.0)
            r = Machine(life, act, 10.0, lead, cost_stock=0.1, cost_down=1.0).run()
            assert r["components"] == n
            for a, b in ((c.sum(), r["cost"]), (t.sum(), r["time"]), (s.sum(), r["stock"]), (d.sum(), r["down"]), (life.sum(), r["up"])):
                close(a, b)


if __name__ == "__main__":
    hand()
    random_cases()
    print("both programs of the running machine agree")
