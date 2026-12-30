"""Procedures of the second seeded-fault experiment (protocol Amendment 1, item N12).

E   established tests of the first experiment
E+  the same with half of the executions spent on random cases with expected values
C1  first version of the checks: one failure, action or none, lead 0, 1, long; perfect and constant predictor; one relabeling
C2  improved checks: C1 with several renewals, two episodes per call, events at every limit; values around every acceptance
    limit; all kinds of relabeling

E and E+ get the number of executions of C2. An error of a function under test counts as a finding of the procedure that ran it.
"""
import copy
import itertools
import math

import numpy as np

import systems2 as S

LONG = 1000.0


class Tally:
    def __init__(self):
        self.runs, self.bad = 0, []

    def run(self, fn, *args):
        self.runs += 1
        try:
            return fn(*args)
        except Exception as e:                                         # noqa: BLE001  error of the evaluator, not of the test
            self.bad.append(f"raised_{type(e).__name__}")
            return None

    def check(self, ok, name):
        if not ok:
            self.bad.append(name)


def within(a, b, relative=False):
    return all(abs(float(x) - float(y)) <= 1e-9 * (max(1.0, abs(float(y))) if relative else 1.0) for x, y in zip(a, b))


# ---------------------------------------------------------------- accounting cases

def first_cases(s, par):
    """The rule of the first version: a single failure at 9, about 10, 11 or just before the horizon, with and without action."""
    out = []
    for H, k, on in itertools.product((25.0, 40.0, 33.0), range(4), (True, False)):
        x, q = (9.0, 10.0, 11.0, H - 1)[k], {**par, "H": H}
        if s == "S6":
            out.append(([[x] + [LONG] * 12], [[2.0] * 13], 10.0 if on else 2 * H, q))
        elif s == "S7":
            x = 10.0 - 1e-6 if k == 1 else x
            out.append(([[math.exp(-((x / par["eta"]) ** par["beta"]))] + [1e-300] * 12], 10.0 if on else 2 * H, q))
        else:
            for m in (1, 2):
                out.append(([[[x] + [LONG] * 12] + [[LONG] * 13 for _ in range(3)]], m, {**q, "T": 10.0, "theta": 8.0 if on else LONG}))
    return out


LIFE = ([7, 13, 5, 11, 9, 12, 6, 14, 8, 10, 15, 7, 9, 12, 11, 8, 13, 6, 10, 9], [10, 4, 16, 8, 12, 10, 3, 9, 17, 6, 11, 8, 10, 14, 5, 12, 7, 10, 9, 13],
        [12, 9, 14, 6, 10, 5, 13, 8, 11, 7, 9, 16, 4, 10, 12, 6, 15, 8, 7, 11], [5, 15, 8, 12, 7, 9, 14, 10, 6, 13, 11, 4, 12, 9, 8, 10, 16, 5, 13, 7])
SHOP = ([3, 12, 4, 9, 2, 15, 5, 7, 11, 3, 6, 8, 14, 2, 9, 4, 10, 5, 3, 7], [11, 2, 6, 14, 3, 8, 12, 4, 9, 5, 13, 2, 7, 10, 3, 6, 15, 4, 8, 5])
DRAW = ([0.62, 0.35, 0.81, 0.47, 0.90, 0.28, 0.55, 0.73, 0.41, 0.66, 0.20, 0.85, 0.50, 0.33, 0.77, 0.60, 0.95, 0.44, 0.70, 0.25] * 2,
        [0.88, 0.52, 0.30, 0.75, 0.43, 0.67, 0.92, 0.38, 0.58, 0.22, 0.80, 0.49, 0.71, 0.36, 0.64, 0.83, 0.27, 0.56, 0.45, 0.78] * 2)


def run_ends(life, fix, tau):
    """Ends and starts of the runs of a trace of S6 without a horizon; used to put a horizon exactly on an event."""
    s, other, out = 0.0, 0.0, []
    for x, w in zip(life, fix):
        end = min(s + x, max(s + tau, other))
        nxt = max(end, other)
        out.append((end, nxt))
        s, other = nxt, nxt + w
    return out


def visits(units, m, T, theta):
    """Visit times of a trace of S8 without a horizon."""
    born, num, last, out = [0.0] * len(units), [0] * len(units), 0.0, []
    for _ in range(6):
        dead = [b + u[k] for b, u, k in zip(born, units, num)]
        last = min(sorted(dead)[m - 1], last + T)
        out.append(last)
        for i in range(len(units)):
            if dead[i] <= last or last - born[i] >= theta:
                born[i], num[i] = last, num[i] + 1
    return out


def further_cases(s, par):
    """Several renewals, two episodes in one call, and events exactly at an age limit, a visit, or the horizon."""
    out, f = [], lambda v: [float(x) for x in v]                       # noqa: E731
    if s == "S6":
        a, b = (f(LIFE[0]), f(SHOP[0])), (f(LIFE[1]), f(SHOP[1]))
        for (x, w), tau in itertools.product((a, b), (6.0, 10.0, 12.0, LONG)):
            ends = run_ends(x, w, tau)
            waits = [e for e in ends if e[1] > e[0]]
            H = [37.0, 61.0, ends[2][0], ends[3][1]] + ([waits[0][1], (waits[0][0] + waits[0][1]) / 2] if waits else [])
            out += [([x], [w], tau, {**par, "H": h}) for h in H]
        out += [([a[0], b[0]], [a[1], b[1]], tau, {**par, "H": H}) for tau in (6.0, 10.0, LONG) for H in (37.0, 61.0)]
    elif s == "S7":
        for u, every, K in itertools.product(DRAW, (12.5, 25.0, 40.0, LONG), (1, 2, 3)):
            out += [([list(u)], every, {**par, "H": H, "K": K}) for H in (50.0, 90.0)]
        out += [([list(DRAW[0]), list(DRAW[1])], every, {**par, "H": H, "K": 2}) for every in (12.5, 25.0) for H in (50.0, 90.0)]
    else:
        a, b = [f(v) for v in LIFE], [f(v[::-1]) for v in LIFE]
        for units, m, (T, theta) in itertools.product((a, b), (1, 2, 3), ((10.0, 5.0), (10.0, 10.0), (17.0, 8.0), (17.0, LONG))):
            v = visits(units, m, T, theta)
            out += [([units], m, {**par, "H": H, "T": T, "theta": theta}) for H in (41.0, v[2], v[3] + 0.5)]
        out += [([a, b], m, {**par, "H": 41.0, "T": T, "theta": 8.0}) for m in (1, 2) for T in (10.0, 17.0)]
    return out


def score_cases(T, F, s, cases, name):
    for args in cases:
        want = S.expected_account(s, *copy.deepcopy(args))
        got = T.run(F[f"{s}_account"], *copy.deepcopy(args))
        T.check(got is None or within(got, want), name)


# ---------------------------------------------------------------- acceptance cases

def discordant(n, k):
    """A ranking of n cases with exactly k pairs in the wrong order."""
    left, out = list(range(n)), []
    for i in range(n):
        j = min(k, len(left) - 1)
        out.append(left.pop(j))
        k -= j
    assert k == 0
    return np.array(out, float)


def boundary_case(s, g, side, rng, par):
    """Targets and predictions whose metric lies 2% inside or outside a limit, or at the next attainable value."""
    y = np.asarray(S.accept_args(s, rng, par, n=40)[0], float)
    k = 0.98 if side else 1.02
    if g == "g_conc":
        y = np.sort(y)
        m = int(np.floor((1 - par[g]) * 780 + 1e-9)) + (0 if side else 1)
        p = y[discordant(40, m).astype(int)]
    elif g == "g_out":
        m = int(np.floor(par[g] * 40 + 1e-9)) + (0 if side else 1)
        p = y * (1 + 0.98 * par["tol"] * rng.choice([-1, 1], 40))
        hit = rng.choice(40, m, replace=False)
        p[hit] = y[hit] * (1 + 1.02 * par["tol"])
    elif g == "g_slope":
        beta = 1 + rng.choice([-1, 1]) * k * par[g]
        p = y.mean() + (y - y.mean()) / beta
    elif g == "g_corr":
        a, e = y - y.mean(), rng.normal(0, 1, 40)
        e = e - e.mean()
        e -= a * (a @ e) / (a @ a)                                     # noise without correlation to the targets
        r = 1 - (1 - par[g]) * k
        p = y + e * np.sqrt((a @ a) / (e @ e) * (1 / r ** 2 - 1))
    else:
        e = rng.normal(0, 1, 40) + (0.5 if g == "g_bias" else 0.0)
        p = y + e * k * par[g] / S.metric(g, y, y + e, par)
    v = S.metric(g, y, p, par)
    ok = v >= par[g] if g in ("g_conc", "g_corr") else abs(v - 1) <= par[g] if g == "g_slope" else v <= par[g]
    assert bool(ok) == side, (s, g, side, v, par[g])
    return y.tolist(), p.tolist()


def exact_case(g, par, k):
    """Metric equal to the limit in binary arithmetic; equality belongs to the accepted side."""
    alt, par = np.tile([1.0, -1.0], 16), dict(par)
    if g in ("g_mae", "g_bias"):
        y = np.tile([4.0, 12.0], 16)
        p, par[g] = y + (alt if g == "g_mae" else 1.0), 0.125
    elif g == "g_out":                                                 # four of 32 cases lie outside, the others exactly at the tolerance
        y = np.full(32, 8.0) + np.repeat([0.0, 8.0], 16)
        par["tol"], par[g] = 0.25, 0.125
        p = y * 1.25
        p[:4] = y[:4] * 1.5
    elif g == "g_conc":                                                # two pairs right, one tie, one pair wrong: 2.5 of 4
        y, p, par[g] = np.array([1.0, 1.0, 2.0, 2.0]), np.array([1.0, 2.0, 2.0, 1.5]), 0.625
    elif g == "g_rsd":
        y = np.tile([4.0, 12.0], 16)
        p, par[g] = y + 2 * np.repeat([1.0, -1.0], 16), 0.5
    elif g == "g_slope":
        p = np.tile([4.0, 12.0], 16)
        y, par[g] = 8 + (p - 8) * (0.75 if k % 2 else 1.25), 0.25
    elif g in ("g_nrmse", "g_max"):
        y = np.tile([0.0, 16.0], 16)
        p, par[g] = y + 2 * alt, 0.125
    else:                                                              # correlation 32 / sqrt(32 x 128)
        y, p, par[g] = np.tile([1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0], 4), np.tile([4.0, 0.0, 0.0, 0.0, -4.0, 0.0, 0.0, 0.0], 4), 0.5
    return y.tolist(), p.tolist(), par


def limits(T, F, s, rng, par, k):
    """One value inside, outside or at one limit; the k-th in a fixed rotation."""
    g, side = k % 3, ("inside", "outside", "equal")[(k // 3) % 3]
    name = S.GATES[s][g]
    if side == "equal":
        y, p, q = exact_case(name, par, k // 9)
    else:
        (y, p), q = boundary_case(s, name, side == "inside", rng, par), par
    got = T.run(F[f"{s}_accept"], y, p, q)
    T.check(got is None or bool(got[g]) == (side != "outside"), f"limit_{side}")


def simple_predictors(T, F, s, j, par):
    for r in range(10):
        y, _ = S.accept_args(s, S.stream(s, "c", j, 1, r), par)
        got = T.run(F[f"{s}_accept"], y, list(y), par)
        T.check(got is None or all(got), "perfect_rejected")
        got = T.run(F[f"{s}_accept"], y, [float(np.mean(y))] * len(y), par)
        T.check(got is None or not all(got), "constant_accepted")


def relabel(T, F, j, par, kinds):
    for r in range(10):
        rng = S.stream("S8", "c", j, 2, r)
        a = S.predict_state(rng)
        base = T.run(F["S8_predict"], a, par)
        orders = [a[::-1], a[1:] + a[:1], a[2:] + a[:2], a[3:] + a[:3], sorted(a), sorted(a, reverse=True)][:kinds]
        for b in orders:
            got = T.run(F["S8_predict"], b, par)
            T.check(got is None or base is None or abs(got - base) <= 0.01, "order_dependent")


# ---------------------------------------------------------------- the four procedures

def c1(F, s, stage, j=10, par=None):
    T, par = Tally(), par or S.setting(s, j)
    if stage == "account":
        score_cases(T, F, s, first_cases(s, par), "expected_value")
    else:
        simple_predictors(T, F, s, j, par)
        if s == "S8":
            relabel(T, F, j, par, 1)
    return T


def c2(F, s, stage, j=10, par=None):
    T, par = Tally(), par or S.setting(s, j)
    if stage == "account":
        score_cases(T, F, s, first_cases(s, par) + further_cases(s, par), "expected_value")
    else:
        simple_predictors(T, F, s, j, par)
        rng = S.stream(s, "c", j, 3)
        for k in range(90):
            limits(T, F, s, rng, par, k)
        if s == "S8":
            relabel(T, F, j, par, 6)
    return T


def all_pass(s, eps, rest, rng):
    """The same policy built a second time: candidate values first, then a gate that admits all of them."""
    cand = [rest[0] * m for m in (3, 2, 1)] if s != "S8" else sorted({rest[0], 3, 4}, reverse=True)
    return eps, [min(a for a, g in zip(cand, [True] * len(cand)) if g)]


def established(T, F, s, stage, budget, rng, par):
    if stage == "account":
        fn, m = F[f"{s}_account"], S.N_EP[s]
        while T.runs < budget:
            args = S.account_args(s, rng, par, n=5)[int(rng.integers(2))]
            eps, rest = [list(e) for e in args[:m]], list(args[m:-1])
            up = {**par, **{k: 3 * par[k] for k in S.COST_KEYS[s]}}
            more = {**par, S.FAIL_KEY[s]: par[S.FAIL_KEY[s]] + 1}
            passed, through = all_pass(s, eps, rest, rng)
            a = T.run(fn, *eps, *rest, par)
            if a is None:
                continue
            T.check(all(np.isfinite(float(v)) and float(v) >= 0 for v in a), "finite")
            for name, call, ok in (("order", (*[e[::-1] for e in eps], *rest, par), lambda b: within(b, a, True)),
                                   ("scaling", (*eps, *rest, up), lambda b: within(b, (3 * a[0], a[1], a[2]), True)),
                                   ("duplication", (*[e + e for e in eps], *rest, par), lambda b: within(b, [2 * v for v in a], True)),
                                   ("all_pass", (*passed, *through, par), lambda b: within(b, a, True)),
                                   ("monotone", (*eps, *rest, more), lambda b: b[0] >= a[0] - 1e-9)):
                if T.runs >= budget:
                    break
                b = T.run(fn, *call)
                T.check(b is None or ok(b), name)
        return
    k = 0
    while T.runs < budget:
        limits(T, F, s, rng, par, k)
        k += 1
        if s == "S8" and T.runs < budget:
            v = T.run(F["S8_predict"], S.predict_state(rng), par)
            T.check(v is None or bool(np.isfinite(v) and v >= 0), "finite")


def e(F, s, stage, budget, j=10, par=None):
    T, par = Tally(), par or S.setting(s, j)
    established(T, F, s, stage, budget, S.stream(s, "e", j, S.STAGES.index(stage)), par)
    return T


def e_plus(F, s, stage, budget, j=10, par=None):
    T, par = Tally(), par or S.setting(s, j)
    rng = S.stream(s, "plus", j, S.STAGES.index(stage))
    established(T, F, s, stage, budget // 2, rng, par)
    k = 0
    while T.runs < budget:
        if stage == "account":
            args = S.account_args(s, rng, par, n=1)[k % 2]
            want, got = S.expected_account(s, *args), T.run(F[f"{s}_account"], *args)
            T.check(got is None or within(got, want, True), "expected_value")
        elif s == "S8" and k % 2:
            st = S.predict_state(rng)
            got = T.run(F["S8_predict"], st, par)
            T.check(got is None or abs(got - S.expected_predict(st, par)) <= 1e-9, "expected_value")
        else:
            y, p = S.accept_args(s, rng, par)
            got = T.run(F[f"{s}_accept"], y, p, par)
            T.check(got is None or tuple(bool(v) for v in got) == S.expected_accept(s, y, p, par), "expected_value")
        k += 1
    return T


def run_all(F, s, stage, j=10, par=None):
    b, a = c2(F, s, stage, j, par), c1(F, s, stage, j, par)
    x, y = e(F, s, stage, b.runs, j, par), e_plus(F, s, stage, b.runs, j, par)
    assert x.runs == y.runs == b.runs, (s, stage, x.runs, y.runs, b.runs)
    return {"E": sorted(set(x.bad)), "E+": sorted(set(y.bad)), "C1": sorted(set(a.bad)), "C2": sorted(set(b.bad)), "runs": b.runs, "runs_C1": a.runs}
