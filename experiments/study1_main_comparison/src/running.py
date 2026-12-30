"""Running machines: the policies of protocol V2 in a simulation that carries every replacement out and credits nothing.

    python running.py smoke           one replicate with engineering seeds against a cycle-by-cycle reference
    python running.py run A B         replicates A to B-1, one file per replicate

Differences from closed_loop.py of Amendment 1: every new tool gets a product type at random, as every episode does; the first 150 cycles are
a run-in and are not counted; policies were chosen with the renewal rule; models are those of the V2 replicates.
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
AMENDMENT, CHANGE_ID = ROOT / "plans/2_amendment.md", "MCL-F08-20261229-026"
sys.path.insert(0, str(V1 / "src"))
sys.path.insert(0, str(ROOT / "experiments/study1_rule_audit/src"))
import run_r1 as R  # noqa: E402  (sets one thread per process)
import closed_loop as C  # noqa: E402
import numpy as np  # noqa: E402

R.BASE = 2720000000
RATIOS, H, NEVER = (5, 10, 20), R.H_SEL, 10 ** 6
M, BURN, N = 40, 150, 650                                              # machines, run-in, all cycles
WINDOW = N - BURN


class World:
    """Everything outside the control of a policy: loads, temperatures, random events, and type and wear limit of every tool."""

    def __init__(self, seed, p, src, m=M):
        rng = np.random.default_rng(seed)
        self.air = np.empty((m, N))
        a = p["air_mu"] + rng.normal(0, p["air_sd_stat"], m)
        for n in range(N):
            a = p["air_mu"] + p["air_rho"] * (a - p["air_mu"]) + rng.normal(0, p["air_sig"], m)
            self.air[:, n] = a
        j = rng.integers(0, len(src["tq"]), (m, N))
        self.dT, self.tq, self.rpm = src["dT"][j], src["tq"][j], src["rpm"][j]
        power = self.tq * self.rpm * 2 * np.pi / 60
        self.shock = ((self.dT < 8.6) & (self.rpm < 1380)) | (power < 3500) | (power > 9000) | (rng.random((m, N)) < 0.001)
        self.limit = rng.uniform(R.r0.TWF_LO, R.r0.TWF_HI, (m, N))     # wear limit and type of a tool that starts at cycle n
        self.type = rng.choice(3, p=p["type_probs"], size=(m, N))
        self.inc, self.thr = R.r0.INC_BY_TYPE[self.type], R.r0.OSF_THR[self.type]
        nxt, self.next_shock = np.full(m, NEVER), np.empty((m, N + 1), dtype=int)
        self.next_shock[:, N] = NEVER
        for n in range(N - 1, -1, -1):
            nxt = np.where(self.shock[:, n], n, nxt)
            self.next_shock[:, n] = nxt

    def wear_end(self, m, s):
        """Cycle in which a tool that starts at cycle s fails by wear or overstrain, NEVER if later than the horizon."""
        w = self.inc[m, s] * np.arange(1, N - s + 1)
        hit = np.flatnonzero((w >= self.limit[m, s]) | (w * self.tq[m, s:] > self.thr[m, s]))
        return s + int(hit[0]) if len(hit) else NEVER

    def rows(self, m, s, e):
        n = np.arange(s, e)
        return np.column_stack([np.full(len(n), self.type[m, s]), self.air[m, n], self.air[m, n] + self.dT[m, n], self.rpm[m, n], self.tq[m, n], self.inc[m, s] * (n - s + 1)])


class Brain(C.Brain):
    """Predicted life and gate decisions of a tool that starts at cycle s of machine m, computed once and in batches."""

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


def models(r):
    """The models of replicate r of the main scenario, trained again from their seeds."""
    b, (df, p, src) = R.BASE, R.context()
    tr = R.r0.gen_pool(b + 1000 + r, 400, p, src, False)
    life = R.HistGradientBoostingRegressor(max_iter=400, learning_rate=0.08, random_state=r)
    life.fit(np.vstack([e["X"] for e in tr]), np.concatenate([e["rul"] for e in tr]))
    Xa, ya = df[R.r0.FEATS].to_numpy(), df["Machine failure"].to_numpy(int)
    gates = [R.RandomForestClassifier(n_estimators=100, min_samples_leaf=2, class_weight="balanced", n_jobs=1, random_state=b + 4000 + 3 * r + g).fit(Xa, ya) for g in range(3)]
    return life, gates, p, src


def policies(r):
    """Policies of replicate r: {name: (kind, parameters)}; equal policies share one simulation."""
    mine = next(x for x in json.loads((RUN / "results/renewal_rows.json").read_text(encoding="utf-8")) if x["s"] == 0 and x["r"] == r)
    out = {}
    for ri, ratio in enumerate(RATIOS):
        h, q = (lambda a: int(mine["h"][a][ri])), (lambda a: mine["p"][a][ri])  # noqa: E731, B023
        out[f"{ratio}|ungated"], out[f"{ratio}|fine"] = ("life", h("ungated")), ("life", h("fine"))
        for f in range(4):
            out[f"{ratio}|gate|{f}"] = ("gate", h(f"gate|{f}"), int(q(f"gate|{f}")))
            out[f"{ratio}|matched|{f}"] = ("life", h(f"matched|{f}"))
            out[f"{ratio}|wear|{f}"] = ("wear", h(f"wear|{f}"), float(q(f"wear|{f}")))
        out[f"{ratio}|wear_limit"], out[f"{ratio}|age_limit"] = ("wear_limit", h("wear_limit")), ("age_limit", h("age_limit"))
        out[f"{ratio}|wear_limit_by_type"] = ("by_type", *mine["by_type"][ri])
    z = np.load(RUN / f"raw/scenario_0/rep_{r:03d}.npz")               # policies chosen with the mode-aware rule
    for cell, ratio, arm, fam, cfg, hh, _ in z["rec"].tolist():
        if cell == 0 and R.ARMS[arm] in ("ungated", "gate"):
            out[f"{ratio}|mode_aware_{R.ARMS[arm]}" + ("" if fam < 0 else f"|{fam}")] = ("life", hh) if fam < 0 else ("gate", hh, cfg)
    for h in H.tolist():
        out[f"0|knows_mode|{h}"] = ("knows_mode", h)                   # acts like the ungated policy, but never before a shock
    out["0|perfect"] = ("perfect",)                                    # one cycle before every failure by wear
    exact = json.loads((RUN / "results/exact.json").read_text(encoding="utf-8"))
    for ratio in RATIOS:
        for kind in ("renewal", "stays"):
            out[f"{ratio}|least_{kind}"] = ("best_age", *exact[str(ratio)][kind]["ages"])
    return out


def trigger(rule, brain, m, s, frm, stop, fw, fs):
    """First cycle in [frm, stop) at which the rule holds for a tool that started at s; NEVER if none."""
    if stop <= frm:
        return NEVER
    kind, w = rule[0], brain.w
    if kind in ("wear_limit", "by_type", "age_limit", "best_age"):
        g = rule[1 + w.type[m, s]] if kind in ("by_type", "best_age") else rule[1]
        n = max(s + (g if kind in ("age_limit", "best_age") else int(np.ceil(g / w.inc[m, s]))) - 1, frm)
        return n if n < stop else NEVER
    if kind == "perfect":
        return fw - 1 if fw <= fs and frm <= fw - 1 < stop else NEVER
    if kind == "knows_mode" and fs < fw:
        return NEVER
    a, b = frm - s, stop - s
    ok = brain.rul[m, s][a:b] <= rule[1]
    if kind == "gate":
        ok &= brain.mask[m, s][1][rule[2], a:b]
    elif kind == "wear":
        ok &= w.inc[m, s] * np.arange(a + 1, b + 1) >= rule[2]
    hit = np.flatnonzero(ok)
    return frm + int(hit[0]) if len(hit) else NEVER


def simulate(rules, brain, keep_tool, machines=None):
    """Replacements, failures by wear, other failures per rule after the run-in; every event advances one tool."""
    machines = range(M) if machines is None else machines
    s, frm = np.zeros((len(rules), M), int), np.zeros((len(rules), M), int)
    count = np.zeros((len(rules), 3), int)
    live = [(i, m) for i in range(len(rules)) for m in machines]
    while live:
        brain.need_life({(m, s[i, m]) for i, m in live if rules[i][0] in ("life", "gate", "wear", "knows_mode")})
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
            t = trigger(rules[i], brain, m, a, f, stop, fw, fs)
            if t < NEVER:
                at, kind = t, 0
            elif stop >= N:
                continue
            elif fw <= fs:
                at, kind = fw, 1
            else:
                at, kind = fs, 2
            count[i, kind] += at >= BURN
            frm[i, m] = at + 1
            if kind < 2 or not keep_tool:
                s[i, m] = at + 1
            if at + 1 < N:
                nxt.append((i, m))
        live = nxt
    return count


def slow(rule, world, life, gates, m, keep_tool):
    """Cycle-by-cycle reference for one rule and one machine; used by the smoke run only."""
    count, start, wear, fresh = [0, 0, 0], 0, 0.0, False
    for n in range(N):
        if fresh:
            start, wear, fresh = n, 0.0, False
        ty = world.type[m, start]
        wear += R.r0.INC_BY_TYPE[ty]
        seen = n >= BURN
        if wear >= world.limit[m, start] or wear * world.tq[m, n] > R.r0.OSF_THR[ty]:
            count[1] += seen
            fresh = True
            continue
        if world.shock[m, n]:
            count[2] += seen
            fresh = not keep_tool
            continue
        kind = rule[0]
        if kind == "wear_limit":
            act = wear >= rule[1]
        elif kind == "by_type":
            act = wear >= rule[1 + ty]
        elif kind in ("age_limit", "best_age"):
            act = n - start + 1 >= rule[1 + ty if kind == "best_age" else 1]
        else:
            # what happens to this tool if nothing is done
            k, wk, next_kind, when = n + 1, wear + R.r0.INC_BY_TYPE[ty], None, None
            while kind in ("knows_mode", "perfect") and k < N and next_kind is None:
                if wk >= world.limit[m, start] or wk * world.tq[m, k] > R.r0.OSF_THR[ty]:
                    next_kind, when = "wear", k
                elif world.shock[m, k]:
                    next_kind, when = "shock", k
                k, wk = k + 1, wk + R.r0.INC_BY_TYPE[ty]
            if kind == "perfect":
                act = next_kind == "wear" and when == n + 1
            else:
                x = np.array([[ty, world.air[m, n], world.air[m, n] + world.dT[m, n], world.rpm[m, n], world.tq[m, n], wear]])
                act = max(life.predict(x)[0], 0.0) <= rule[1]
                if act and kind == "wear":
                    act = wear >= rule[2]
                if act and kind == "gate":
                    act = bool(C.gate_masks(x, gates)[rule[2], 0])
                if act and kind == "knows_mode":
                    act = next_kind != "shock"
        if act:
            count[0] += seen
            fresh = True
    return count


def one(r, seed):
    t = time.perf_counter()
    life, gates, p, src = models(r)
    pol = policies(r)
    rules = sorted(set(pol.values()), key=str)
    world = World(seed, p, src)
    out = {"replicate": r, "seed": seed, "cycles": M * WINDOW, "policies": {k: rules.index(v) for k, v in pol.items()}, "rules": [list(x) for x in rules],
           "shock_rate": float(world.shock[:, BURN:].mean())}
    brain = Brain(world, life, gates)
    for name, keep in (("new_tool", False), ("tool_stays", True)):
        out[name] = simulate(rules, brain, keep).tolist()
    out["seconds"] = time.perf_counter() - t
    return out, (world, life, gates, rules)


def main():
    d = RUN / "raw/running"
    if sys.argv[1] == "smoke":
        out, (world, life, gates, rules) = one(0, 2724009000)
        print("seconds", round(out["seconds"], 1), "rules", len(rules))
        first, bad = {}, 0
        for i, x in enumerate(rules):
            first.setdefault(x[0], []).append(i)
        for kind, idx in first.items():
            for i in idx[-1:]:
                for name, keep in (("new_tool", False), ("tool_stays", True)):
                    want = np.sum([slow(rules[i], world, life, gates, m, keep) for m in (3, 17)], axis=0)
                    got = simulate([rules[i]], Brain(world, life, gates), keep, machines=(3, 17))[0]
                    bad += int(not np.array_equal(want, got))
                    print(rules[i], name, want.tolist(), got.tolist())
        print("differences from the cycle-by-cycle reference:", bad)
        sys.exit(1 if bad else 0)
    d.mkdir(parents=True, exist_ok=True)
    for r in range(int(sys.argv[2]), int(sys.argv[3])):
        f = d / f"rep_{r:03d}.json"
        if f.is_file():
            continue
        out, _ = one(r, 2724000000 + r)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(out) + "\n", encoding="utf-8")
        os.replace(tmp, f)
        print(r, f"{out['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
