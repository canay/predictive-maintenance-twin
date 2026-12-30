"""Item N9 of protocol Amendment 1: policies in a simulation that carries the replacement out and credits nothing.

    python closed_loop.py smoke            one replicate with engineering seeds, internal checks
    python closed_loop.py run A B          replicates A to B-1, one file per replicate
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[1]
V1 = ROOT / "experiments/study1_first_replicates"
sys.path.insert(0, str(V1 / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_r1 as R  # noqa: E402  (sets one thread per process)
import fast_shap  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier  # noqa: E402

LOCK = R.LOCK_TOOL
RATIOS, H = (5, 10, 20), R.H_SEL
N, TYPES = 500, np.repeat([0, 1, 2], [24, 12, 4])                      # cycles, machines of types L, M, H
P = 1.1
NEVER = 10 ** 6


def models(r):
    """The models of replicate r of the main scenario, trained again from their seeds."""
    b, (df, p, src) = R.BASE, R.context()
    tr = R.r0.gen_pool(b + 1000 + r, 400, p, src, False)
    life = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.08, random_state=r)
    life.fit(np.vstack([e["X"] for e in tr]), np.concatenate([e["rul"] for e in tr]))
    Xa, ya = df[R.r0.FEATS].to_numpy(), df["Machine failure"].to_numpy(int)
    gates = [RandomForestClassifier(n_estimators=100, min_samples_leaf=2, class_weight="balanced", n_jobs=1, random_state=b + 4000 + 3 * r + g).fit(Xa, ya) for g in range(3)]
    return life, gates, p, src


class World:
    """Everything outside the control of a policy: loads, temperatures, random events, and the wear limit of every tool."""

    def __init__(self, seed, p, src):
        rng, m = np.random.default_rng(seed), len(TYPES)
        self.air = np.empty((m, N))
        a = p["air_mu"] + rng.normal(0, p["air_sd_stat"], m)
        for n in range(N):
            a = p["air_mu"] + p["air_rho"] * (a - p["air_mu"]) + rng.normal(0, p["air_sig"], m)
            self.air[:, n] = a
        j = rng.integers(0, len(src["tq"]), (m, N))
        self.dT, self.tq, self.rpm = src["dT"][j], src["tq"][j], src["rpm"][j]
        power = self.tq * self.rpm * 2 * np.pi / 60
        self.shock = ((self.dT < 8.6) & (self.rpm < 1380)) | (power < 3500) | (power > 9000) | (rng.random((m, N)) < 0.001)
        self.limit = rng.uniform(R.r0.TWF_LO, R.r0.TWF_HI, (m, N))     # limit of a tool that starts at cycle n
        self.inc, self.thr = R.r0.INC_BY_TYPE[TYPES], R.r0.OSF_THR[TYPES]
        nxt, self.next_shock = np.full(m, NEVER), np.empty((m, N + 1), dtype=int)
        self.next_shock[:, N] = NEVER
        for n in range(N - 1, -1, -1):
            nxt = np.where(self.shock[:, n], n, nxt)
            self.next_shock[:, n] = nxt

    def wear_end(self, m, s):
        """Cycle in which a tool that starts at cycle s fails by wear or overstrain, NEVER if later than the horizon."""
        w = self.inc[m] * np.arange(1, N - s + 1)
        hit = np.flatnonzero((w >= self.limit[m, s]) | (w * self.tq[m, s:] > self.thr[m]))
        return s + int(hit[0]) if len(hit) else NEVER

    def rows(self, m, s, e):
        n = np.arange(s, e)
        return np.column_stack([np.full(len(n), TYPES[m]), self.air[m, n], self.air[m, n] + self.dT[m, n], self.rpm[m, n], self.tq[m, n], self.inc[m] * (n - s + 1)])


class Brain:
    """Predicted life and gate decisions of a tool that starts at cycle s of machine m, computed once and in batches."""

    def __init__(self, world, life, gates):
        self.w, self.life, self.gates, self.end, self.rul, self.mask, self.n_rows = world, life, gates, {}, {}, {}, 0

    def need_life(self, keys):
        todo = sorted(k for k in keys if k not in self.rul)
        if not todo:
            return
        for k in todo:
            self.end[k] = self.w.wear_end(*k)
        X = [self.w.rows(m, s, min(self.end[m, s], N)) for m, s in todo]
        size = np.cumsum([len(x) for x in X])
        full = [x for x in X if len(x)]
        v = np.maximum(self.life.predict(np.vstack(full)), 0.0) if full else np.zeros(0)
        for k, part in zip(todo, np.split(v, size[:-1])):
            self.rul[k] = part

    def need_masks(self, asks):
        """asks: {(m, s): h}; gate decisions of all 31 configurations for the cycles with a predicted life of at most h."""
        todo, X = [], []
        for k, h in asks.items():
            have = self.mask.get(k)
            if have is not None and have[0] >= h:
                continue
            i = np.flatnonzero(self.rul[k] <= h)
            todo.append((k, h, i))
            X.append(self.w.rows(k[0], k[1], k[1] + len(self.rul[k]))[i])
        if not todo:
            return
        x = np.vstack(X)
        self.n_rows += len(x)
        out = gate_masks(x, self.gates) if len(x) else np.zeros((31, 0), bool)
        at = 0
        for k, h, i in todo:
            full = np.zeros((31, len(self.rul[k])), bool)
            full[:, i] = out[:, at:at + len(i)]
            at += len(i)
            self.mask[k] = (h, full)


def gate_masks(x, gates):
    """compute_masks for rows that are candidates already."""
    class Zero:
        @staticmethod
        def predict(z):
            return np.zeros(len(z))
    return fast_shap.compute_masks(x, Zero, gates, R.r0.CONFIGS, 0)[2]


def policies(r):
    """Selected policies of replicate r: {name: (kind, parameters)}; equal policies share one simulation."""
    z = np.load(V1 / f"raw/scenario_0/rep_{r:03d}.npz")
    rows = json.loads((RUN / "results/stored_rows.json").read_text(encoding="utf-8"))
    mine = next(x for x in rows if x["s"] == 0 and x["r"] == r)
    out = {}
    for (cell, ratio, arm, fam, cfg, h, j), cut in zip(z["rec"].tolist(), z["cut"].tolist()):
        name = R.ARMS[arm]
        if cell != 0 or name in ("permuted", "ungated_corrsel", "gate_corrsel"):
            continue
        rule = ("life", h) if cfg < 0 and j < 0 else ("gate", h, cfg) if cfg >= 0 else ("wear", h, cut)
        out[f"{ratio}|{name}|{fam}"] = rule
    for ri, ratio in enumerate(RATIOS):
        for name in ("wear_limit", "age_limit"):
            out[f"{ratio}|{name}|-1"] = (name, mine["n2"][name]["limit"][ri])
        out[f"{ratio}|wear_limit_by_type|-1"] = ("by_type", *mine["n2"]["wear_limit_by_type"]["limit"][ri])
    return out


def trigger(rule, brain, m, s, frm, stop):
    """First cycle in [frm, stop) at which the rule holds for a tool that started at s; NEVER if none."""
    if stop <= frm:
        return NEVER
    kind = rule[0]
    if kind in ("wear_limit", "by_type", "age_limit"):
        g = rule[1 + TYPES[m]] if kind == "by_type" else rule[1]
        n = s + (g if kind == "age_limit" else int(np.ceil(g / brain.w.inc[m]))) - 1
        n = max(n, frm)
        return n if n < stop else NEVER
    a, b = frm - s, stop - s
    ok = brain.rul[m, s][a:b] <= rule[1]
    if kind == "gate":
        ok &= brain.mask[m, s][1][rule[2], a:b]
    elif kind == "wear":
        ok &= brain.w.inc[m] * np.arange(a + 1, b + 1) >= rule[2]
    hit = np.flatnonzero(ok)
    return frm + int(hit[0]) if len(hit) else NEVER


def simulate(rules, brain, keep_tool):
    """Actions, failures by wear, other failures per rule and machine type over N cycles; every event advances one tool."""
    M = len(TYPES)
    s, frm = np.zeros((len(rules), M), int), np.zeros((len(rules), M), int)   # start of the tool, first cycle of the next decision
    count = np.zeros((len(rules), 3, 3), int)
    live = [(i, m) for i in range(len(rules)) for m in range(M)]
    while live:
        brain.need_life({(m, s[i, m]) for i, m in live if rules[i][0] in ("life", "gate", "wear")})
        asks = {}
        for i, m in live:
            if rules[i][0] == "gate":
                asks[m, s[i, m]] = max(asks.get((m, s[i, m]), 0), rules[i][1])
        brain.need_masks(asks)
        nxt = []
        for i, m in live:
            a, f = s[i, m], frm[i, m]
            if (m, a) not in brain.end:
                brain.end[m, a] = brain.w.wear_end(m, a)
            fw, fs = brain.end[m, a], int(brain.w.next_shock[m, min(f, N)])
            stop = min(fw, fs, N)                                      # a decision needs a cycle without a failure
            t = trigger(rules[i], brain, m, a, f, stop)
            q = TYPES[m]
            if t < NEVER:
                count[i, q, 0] += 1
                s[i, m] = frm[i, m] = t + 1
            elif stop >= N:
                continue
            elif fw <= fs:
                count[i, q, 1] += 1
                s[i, m] = frm[i, m] = fw + 1
            else:
                count[i, q, 2] += 1
                frm[i, m] = fs + 1
                if not keep_tool:
                    s[i, m] = fs + 1
            if frm[i, m] < N:
                nxt.append((i, m))
        live = nxt
    return count


def slow(rule, world, life, gates, m, keep_tool):
    """Cycle-by-cycle reference for one rule and one machine; used by the smoke run only."""
    wear, limit, count, fresh = 0.0, world.limit[m, 0], [0, 0, 0], False
    for n in range(N):
        if fresh:
            wear, limit, fresh = 0.0, world.limit[m, n], False
        wear += world.inc[m]
        if wear >= limit or wear * world.tq[m, n] > world.thr[m]:
            count[1] += 1
            fresh = True
            continue
        if world.shock[m, n]:
            count[2] += 1
            fresh = not keep_tool
            continue
        x = np.array([[TYPES[m], world.air[m, n], world.air[m, n] + world.dT[m, n], world.rpm[m, n], world.tq[m, n], wear]])
        kind = rule[0]
        if kind == "wear_limit":
            act = wear >= rule[1]
        elif kind == "by_type":
            act = wear >= rule[1 + TYPES[m]]
        elif kind == "age_limit":
            act = wear / world.inc[m] >= rule[1]
        else:
            act = max(life.predict(x)[0], 0.0) <= rule[1]
            if act and kind == "wear":
                act = wear >= rule[2]
            if act and kind == "gate":
                act = bool(gate_masks(x, gates)[rule[2], 0])
        if act:
            count[0] += 1
            fresh = True
    return count


def one(r, seed):
    t = time.perf_counter()
    life, gates, p, src = models(r)
    pol = policies(r)
    rules = sorted(set(pol.values()), key=str)
    world = World(seed, p, src)
    out = {"replicate": r, "seed": seed, "policies": {k: rules.index(v) for k, v in pol.items()}, "rules": [list(x) for x in rules]}
    brain = Brain(world, life, gates)
    for name, keep in (("new_tool", False), ("tool_stays", True)):
        out[name] = simulate(rules, brain, keep).tolist()
    out["seconds"], out["masked_rows"] = time.perf_counter() - t, brain.n_rows
    return out, (world, life, gates, rules)


def main():
    d = RUN / "raw/closed_loop"
    d.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "smoke":
        out, (world, life, gates, rules) = one(0, 2712009000)
        print("seconds", round(out["seconds"], 1), "rules", len(rules), "rows with gate decisions", out["masked_rows"])
        pick, bad = {}, 0
        for i, x in enumerate(rules):
            pick.setdefault(x[0], []).append(i)
        machines = [0, 25, 38]
        for kind, idx in pick.items():
            i = idx[0]
            for name, keep in (("new_tool", False), ("tool_stays", True)):
                want = np.zeros((3, 3), int)
                for m in machines:
                    want[TYPES[m]] += slow(rules[i], world, life, gates, m, keep)
                sub = Sub(world, machines)
                got = simulate_subset(rules[i], sub, life, gates, keep)
                bad += int(not np.array_equal(want, got))
                print(kind, name, want.sum(0).tolist(), got.sum(0).tolist())
        print("differences from the cycle-by-cycle reference:", bad)
        sys.exit(1 if bad else 0)
    for r in range(int(sys.argv[2]), int(sys.argv[3])):
        f = d / f"rep_{r:03d}.json"
        if f.is_file():
            continue
        out, _ = one(r, 2712000000 + r)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(out) + "\n", encoding="utf-8")
        os.replace(tmp, f)
        print(r, f"{out['seconds']:.0f}s", flush=True)


class Sub:
    def __init__(self, world, machines):
        self.world, self.machines = world, set(machines)


def simulate_subset(rule, sub, life, gates, keep):
    """The fast simulation restricted to a few machines."""
    global TYPES
    w, keepers = sub.world, sorted(sub.machines)
    old = TYPES
    small = object.__new__(World)
    for k in ("air", "dT", "tq", "rpm", "limit", "next_shock", "inc", "thr", "shock"):
        setattr(small, k, getattr(w, k)[keepers])
    try:
        TYPES = old[keepers]
        return simulate([rule], Brain(small, life, gates), keep)[0]
    finally:
        TYPES = old


if __name__ == "__main__":
    main()
