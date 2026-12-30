"""Which accounting rule is right? Machines that run on after every replacement give the answer in less than a minute.

    python validate_rule.py

Needs NumPy only. A tool fails by wear with a hazard that grows with its age. Shocks strike with the same probability in every cycle, whatever tool
is in the machine. Policies are fixed replacement ages. The two rules see histories that end at the first failure; the machines run on.
"""
import numpy as np

P, K, SHOCK, CYCLES = 1.1, 10.5, 0.0217, 4_000_000                     # replacement, failure, shocks per cycle, simulated cycles per policy


def wear_hazard(age):
    """Probability of a wear failure in a cycle that a tool of this age (1, 2, ...) survived so far."""
    return np.clip((age - 60) / 60, 0, 1) ** 2


def running(limit, keep_tool, rng):
    """Cost per cycle of a machine that runs on; the tool is replaced after `limit` cycles without a failure in the last one."""
    shock, u = rng.random(CYCLES) < SHOCK, rng.random(CYCLES)
    h, age, cost = wear_hazard(np.arange(0, 400)), 0, 0.0
    for n in range(CYCLES):
        age += 1
        if u[n] < h[age]:
            cost, age = cost + K, 0
        elif shock[n]:
            cost += K
            age = age if keep_tool else 0
        elif age >= limit:
            cost, age = cost + P, 0
    return cost / CYCLES


def histories(n, rng):
    """Undisturbed histories up to the first failure: life and whether wear ended it."""
    life, by_wear, alive = np.zeros(n, int), np.zeros(n, bool), np.arange(n)
    age = 0
    while len(alive):
        age += 1
        w = rng.random(len(alive)) < wear_hazard(age)
        s = ~w & (rng.random(len(alive)) < SHOCK)
        life[alive[w | s]] = age
        by_wear[alive[w]] = True
        alive = alive[~(w | s)]
    return life, by_wear


def rules(limit, life, by_wear):
    act = life > limit
    renewal = (P * act.sum() + K * (~act).sum()) / np.where(act, limit, life).sum()
    closed = act & by_wear
    mode_aware = (P * act.sum() + K * (~closed).sum()) / np.where(closed, limit, life).sum()
    return renewal, mode_aware


if __name__ == "__main__":
    rng = np.random.default_rng(20261229)
    life, by_wear = histories(1_000_000, rng)
    print(f"{'age':>5} {'machine, new tool':>18} {'renewal rule':>13} {'mode-aware rule':>16} {'machine, tool stays':>20}")
    for limit in (30, 50, 70, 90, 399):
        new, stays = running(limit, False, rng), running(limit, True, rng)
        a, b = rules(limit, life, by_wear)
        print(f"{limit if limit < 399 else 'none':>5} {new:18.4f} {a:13.4f} {b:16.4f} {stays:20.4f}")
        assert abs(a / new - 1) < 0.02, "the renewal rule should agree with the machine"
    print("The renewal rule agrees with machines that get a new tool after every failure. If the tool stays after a shock, no rule on single histories does.")
