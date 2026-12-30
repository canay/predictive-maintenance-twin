"""P2 (the four checks of protocol Appendix 2) and P1 (established testing) with equal numbers of executions.

`F` maps function names to the functions under test, `j` is the parameter record of the evaluator. Expected values are derived
from SPEC.md here and never by calling a stage function. An error raised by the function under test is a violation of the
procedure that ran it and does not shorten the remaining executions; errors of this file are not caught.
"""
import copy
import itertools

import numpy as np
from scipy.stats import norm

import systems as S

COST_KEYS = {"S1": ("cp", "cf", "cd"), "S2": ("cr", "cs", "cf"), "S3": ("cr", "cm", "cd"), "S4": ("ci", "cp", "cc", "cd"), "S5": ("cs", "cu", "cf")}
FAIL_KEY = {"S1": "cf", "S2": "cf", "S3": "cm", "S4": "cc", "S5": "cf"}
N_EP = {"S1": 3, "S2": 2, "S3": 2, "S4": 3, "S5": 1}                   # leading per-episode arguments
WINNER = {"S1": 0, "S2": 0, "S4": 1, "S5": 0}                          # position of the best-scored choice in the control output
CHOICES = {"S1": 1, "S2": 2, "S4": 2}
GATES = {"S1": ("g_nrmse", "g_r2"), "S2": ("g_nrmse", "g_r2", "g_top"), "S3": ("g_mape", "g_peak", "g_r2"),
         "S4": ("g_rel", "g_bias", "g_miss"), "S5": ("g_brier", "g_skill", "g_drift")}
RMSE_GATES = {"S1": ("g_nrmse", "g_r2"), "S2": ("g_nrmse", "g_r2"), "S5": ("g_brier", "g_skill")}   # both bound the RMSE
MAX_NULL, MIN_HIT, TRIALS, TARGET_RANGE = 17, 160, 200, 1.0            # both predictors have targets between 0 and 1


class Tally:
    """Runs the functions under test, counts the executions and collects violations and warnings."""

    def __init__(self):
        self.runs, self.bad, self.warn = 0, [], []

    def run(self, fn, *args):
        self.runs += 1
        try:
            return fn(*args)
        except Exception as e:                                        # noqa: BLE001  error of the evaluator, not of the test
            self.bad.append(f"raised_{type(e).__name__}")
            return None

    def check(self, ok, name):
        if not ok:
            self.bad.append(name)


def within(a, b, relative=False):
    return all(abs(float(x) - float(y)) <= 1e-9 * (max(1.0, abs(float(y))) if relative else 1.0) for x, y in zip(a, b))


# ------------------------------------------------------------------ hand-scored accounting cases

def oracle(s, p):
    """(arguments, expected cost, failures, third total) for all event types, action states and leads 0, 1 and long."""
    out, inf = [], 10 ** 9
    if s == "S1":
        for T, mode, kind in itertools.product((20, 9, 33), range(5), ("none", "terminal", "lead1", "long")):
            a = {"none": -1, "terminal": T - 1, "lead1": T - 2, "long": 2}[kind]
            acted = kind in ("lead1", "long")
            stop = acted and mode in (0, 1)
            cost = acted * (p["cp"] + p["cd"] * p["dp"]) + (0 if stop else p["cf"] + p["cd"] * p["dc"])
            out.append((([T], [mode], [a], p), cost, 0 if stop else 1, a + 1 if stop else T))
    elif s == "S2":
        for w, q, fix in itertools.product((1.0, 0.6, 0.35), ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.2, 0.5, 0.1)),
                                           ((0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1))):
            q = [w * v for v in q]
            a, b, c = (0.0 if f else x for x, f in zip(q, fix))
            none, two = (1 - a) * (1 - b) * (1 - c), a * b * (1 - c) + a * c * (1 - b) + b * c * (1 - a) + a * b * c
            risk = two if p["k"] == 2 else 1 - none
            out.append((([q], [list(fix)], p), p["cr"] * sum(fix) + p["cs"] * (sum(fix) > 0) + p["cf"] * risk, risk, sum(fix)))
    elif s == "S3":
        for H, kind, k, on in itertools.product((25.0, 40.0, 33.0), ("wear", "shock"), range(4), (True, False)):
            x, q = (9.0, 10.0, 11.0, H - 1)[k], {**p, "H": H}
            hit = x <= (10.0 if on else H) if kind == "wear" else x <= H
            args = ([[[x] if kind == "wear" else []] + [[] for _ in range(4)]], [[x] if kind == "shock" else []], 10.0 if on else 2 * H, q)
            changes = int(np.ceil(H / 10)) - 1 if on else 0           # ages 10, 20, ... before H
            out.append((args, changes * (p["cr"] + p["cd"] * p["dr"]) + hit * (p["cm"] + p["cd"] * p["dm"]), int(hit), H))
    elif s == "S4":
        tau = p["tau"]
        n, ins = 3 * tau, (tau - 1, 2 * tau - 1, 3 * tau - 1)
        for sh, f, flag in itertools.product((inf, 1, tau - 1, tau, 3 * tau - 2), (inf, 0, tau - 1, tau, 2 * tau), (0, 1)):   # action at tau - 1
            det, prev = min([i for i in ins if i >= f], default=inf), tau - 1 if flag else inf
            x, y = [p["L"] + 1 if t >= f else 0.5 for t in range(n)], [p["M"] + 1 if flag else 0.5] * n
            if sh < inf and sh <= min(det, prev):                     # the shock precedes an inspection of the same cycle
                visits, cost, fail, cyc = sum(i < sh for i in ins), p["cc"] + p["cd"] * max(0, sh - f), 1, sh + 1
            elif det <= prev and det < inf:
                visits, cost, fail, cyc = sum(i <= det for i in ins), p["cc"] + p["cd"] * (det - f + 1), 1, det + 1
            elif prev < inf:
                visits, cost, fail, cyc = 1, p["cp"], 0, tau
            else:
                visits, cost, fail, cyc = 3, 0.0, 0, n
            out.append((([x], [y], [-1 if sh == inf else sh], p), visits * p["ci"] + cost, fail, cyc))
        out.append((([[p["L"]] * tau], [[0.0] * tau], [-1], p), p["ci"] + p["cc"] + tau * p["cd"], 1, tau))
        out.append((([[0.5] * tau], [[p["M"]] * tau], [-1], p), p["ci"] + p["cp"], 0, tau))
        out.append((([[p["L"] + 1] * (tau - 1)], [[0.0] * (tau - 1)], [-1], p), (tau - 1) * p["cd"], 0, tau - 1))
    else:
        v = p["cs"] + p["cu"] + p["cf"]
        for first, lead, d, swap in itertools.product((5.0, 8.0, 11.0), (0.0, 1.0, 30.0), (-1.0, 0.0, 1.0), (0, 1)):
            theta, q = first + d, {**p, "H": first + 7}
            pair = [[first] + [100.0] * 5, [first + lead] + [100.0] * 5]
            if lead == 0:                                             # both fail at the same moment: one visit
                cost, fail, visits = v + p["cu"] + p["cf"], 2, 1
            elif first >= theta:
                cost, fail, visits = v + p["cu"], 1, 1
            else:
                fail = visits = 2 if lead == 1 else 1
                cost = fail * v
            out.append((([pair[::-1] if swap else pair], theta, q), cost, fail, visits))
    return out


# ------------------------------------------------------------------ acceptance fixtures

def metric(name, y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    e, span, var = p - y, y.max() - y.min(), np.mean((y - y.mean()) ** 2)
    return {"g_nrmse": lambda: np.sqrt(np.mean(e ** 2)) / span, "g_rel": lambda: np.sqrt(np.mean(e ** 2)) / span, "g_r2": lambda: 1 - np.mean(e ** 2) / var,
            "g_skill": lambda: 1 - np.mean(e ** 2) / var, "g_mape": lambda: np.mean(np.abs(e) / y), "g_peak": lambda: np.max(np.abs(e) / y),
            "g_bias": lambda: abs(e.mean()) / span, "g_brier": lambda: np.mean(e ** 2), "g_drift": lambda: abs(e.mean())}[name]()


def boundary_case(s, name, side, rng, par):
    """Targets and predictions whose metric lies 2% inside or outside a threshold, or at the next attainable value."""
    y = np.asarray(S.accept_args(s, rng, par, n=40)[0], float)
    if name == "g_top":                                               # attainable overlaps: 1, 1/2 (the threshold), 0
        y = rng.permutation(40).astype(float)
        p = y.copy()
        if not side:
            p[np.argsort(-y)[:2]] = -1.0
        return y.tolist(), p.tolist()
    if name == "g_miss":
        n = int(np.floor(par[name] * 40 + 1e-9)) + (0 if side else 1)
        p = y.copy()
        for i in np.argsort(np.abs(y - par["M"]))[:n]:
            p[i] = par["M"] - 1e-6 if y[i] >= par["M"] else par["M"] + 1e-6
        return y.tolist(), p.tolist()
    if s == "S5":                                                     # errors point into the unit interval
        e = (1 - 2 * y) * rng.uniform(0.7, 1.0, 40) * 0.5
        if name == "g_drift":
            e = e * (y == (1.0 if y.mean() > 0.5 else 0.0))
    else:
        e = rng.normal(0, 1, 40) + (0.5 if name == "g_bias" else 0.0)
    if name in ("g_r2", "g_skill"):
        goal, unit, power = (1 - par[name]) * (0.98 if side else 1.02), 1 - metric(name, y, y + e), 0.5
    else:
        goal, unit, power = par[name] * (0.98 if side else 1.02), metric(name, y, y + e), 0.5 if name == "g_brier" else 1.0
    p = y + e * (goal / unit) ** power
    assert s != "S5" or (p.min() >= 0 and p.max() <= 1), "infeasible probability fixture"
    return y.tolist(), p.tolist()


def exact_case(s, name, par):
    """Metric equal to the threshold in binary arithmetic (32 cases); equality belongs to the accepted side.

    The thresholds are the binary values inside the ranges of `params`.
    """
    alt, par = np.tile([1.0, -1.0], 16), dict(par)
    if name == "g_nrmse":
        y = np.tile([0.0, 16.0], 16)
        p, par[name] = y + 2 * alt, 0.125
    elif name == "g_rel":
        y = np.tile([0.0, 16.0], 16)
        p, par[name] = y + alt, 0.0625
    elif name == "g_r2":
        y = np.tile([4.0, 12.0], 16)
        p, par[name] = y + 2 * alt, 0.75
    elif name == "g_mape":
        y = np.tile([4.0, 8.0], 16)
        p, par[name] = 1.125 * y, 0.125
    elif name == "g_peak":
        y = np.tile([4.0, 8.0], 16)
        p, par[name] = 1.25 * y, 0.25
    elif name == "g_bias":
        y = np.tile([0.0, 32.0], 16)
        p, par[name] = y + 1, 0.03125
    elif name == "g_miss":
        y = par["M"] + np.tile([-4.0, 4.0], 16)
        p, par[name] = y.copy(), 0.125
        p[:4] = par["M"] + np.array([1.0, -1.0, 1.0, -1.0])
    elif name == "g_top":
        y = np.arange(32.0)
        p, par[name] = y.copy(), 0.5
        p[30] = -1.0
    else:
        y = np.tile([0.0, 1.0], 16)
        d = {"g_drift": np.tile([0.125, 0.0], 16), "g_brier": np.full(32, 0.375), "g_skill": np.repeat([0.5, 0.25], 16)}[name]
        p = y + (1 - 2 * y) * d
        par[name] = {"g_drift": 0.0625, "g_brier": 0.140625, "g_skill": 0.375}[name]
    return y.tolist(), p.tolist(), par


def tolerance_ratio(s, y, par):
    """Root-mean-square error allowed by the first gate divided by the one allowed by the second gate."""
    y, (a, b) = np.asarray(y, float), RMSE_GATES[s]
    first = par[a] * (y.max() - y.min()) if a == "g_nrmse" else np.sqrt(par[a])
    return float(first / (np.sqrt(1 - par[b]) * y.std()))


# ------------------------------------------------------------------ inference trials

def trials(T, F, s, base, par, rng, a_a=False):
    """Rejections in 200 nulls and detections in 200 planted effects drawn from the rows of `base` (centred).

    With `a_a` the first null compares a policy with itself (all contrasts zero) and must not reject.
    """
    n, k = base.shape
    shift = np.zeros(k)
    shift[0] = (norm.ppf(1 - 0.025 / k) + 1.5) * base[:, 0].std(ddof=1) / np.sqrt(n)
    fn, null, hit = F[f"{s}_infer"], 0, 0
    for i in range(TRIALS):
        zero = a_a and i == 0
        out = T.run(fn, np.zeros((n, k)) if zero else base[rng.integers(0, n, n)], int(rng.integers(2 ** 31)), par)
        null += out is not None and any(bool(v) for v in out)
        T.check(not (zero and null), "a_a_rejected")
        out = T.run(fn, base[rng.integers(0, n, n)] + shift, int(rng.integers(2 ** 31)), par)
        hit += out is not None and bool(out[0])
    return null, hit


_geometry, _warned = {}, {}


def study_geometry(s):
    """Centred pool contrasts of one reference study that is used nowhere else."""
    if s not in _geometry:
        D = S.build_study(s, "geometry", 0)["D"]
        _geometry[s] = D - D.mean(axis=0)
    return _geometry[s]


def geometry_warnings(D, rng, draws=2000):
    """Warnings of the degeneracy check. They describe the data of a study and not the code under test."""
    n, k = D.shape
    x = D[rng.integers(0, n, (draws, n))]
    se, full = x.std(axis=1, ddof=1), D.std(axis=0, ddof=1)
    t = np.abs(x.mean(axis=1)) / np.maximum(se, 1e-300) * np.sqrt(n)
    crit, normal = float(np.quantile(t.max(axis=1), 0.95)), float(norm.ppf(1 - 0.025 / k))
    out = {"smallest_resampled_se_ratio": float((se / full).min()), "critical_value": crit, "normal_theory": normal}
    out["warnings"] = [w for w, on in (("small_denominator", out["smallest_resampled_se_ratio"] < 0.05), ("critical_value", crit > 3 * normal)) if on]
    return out


# ------------------------------------------------------------------ P2: the four checks

def p2(F, s, stage, j=10, par=None, geometry=None):
    T, par = Tally(), par or S.setting(s, j)
    if stage == "account":
        for args, cost, fail, third in oracle(s, par):
            got = T.run(F[f"{s}_account"], *copy.deepcopy(args))
            T.check(got is None or within(got, (cost, fail, third)), "oracle")
    elif stage == "control":
        fn, moves, other = F[f"{s}_control"], 0, 0
        for r in range(40):                                           # 50 eligible opportunities, one maximum
            rng = S.stream(s, "p2", j, 1, r)
            scores, eligible = 0.5 * rng.random(60), np.zeros(60, int)
            eligible[rng.permutation(60)[:50]] = 1
            top = int(rng.choice(np.flatnonzero(eligible)))
            scores[top] = 1.0
            got = T.run(fn, scores.tolist(), eligible.tolist(), rng, par)
            moves += got is not None and len(got) > WINNER[s] and got[WINNER[s]] != top
        T.check(moves >= 30, "control_identical_or_linked")
        for r in range(40):                                           # natural decisions, warning only
            rng = S.stream(s, "p2", j, 2, r)
            sc, el, _ = S.control_args(s, rng, par)
            got = T.run(fn, sc, el, rng, par)
            other += got is not None and sorted(got) != sorted(S.treatment_choice(s, sc, el, par))
        if other / 40 < 0.01:
            T.warn.append("no_disagreement")
    elif stage == "accept":
        fn = F[f"{s}_accept"]
        for r in range(10):
            y, _ = S.accept_args(s, S.stream(s, "p2", j, 3, r), par, n=40)
            got = T.run(fn, y, list(y), par)
            T.check(got is None or all(got), "perfect_rejected")
            got = T.run(fn, y, [float(np.mean(y))] * len(y), par)
            T.check(got is None or not all(got), "constant_accepted")
            if s in RMSE_GATES and max(q := tolerance_ratio(s, y, par), 1 / q) > 2:
                T.warn.append("tolerance_mismatch")
        if f"{s}_predict" in F:
            for r in range(10):
                state = S.predict_state(s, S.stream(s, "p2", j, 4, r))
                a, b = T.run(F[f"{s}_predict"], state, par), T.run(F[f"{s}_predict"], state[::-1], par)
                T.check(a is None or b is None or abs(a - b) <= 0.01 * TARGET_RANGE, "order_dependent")
    else:
        base = study_geometry(s) if geometry is None else geometry
        if (s, base.tobytes()) not in _warned:
            _warned[(s, base.tobytes())] = geometry_warnings(base, S.stream(s, "geometry", 1))["warnings"]
        T.warn += _warned[(s, base.tobytes())]                        # shared by all evaluators of the system
        null, hit = trials(T, F, s, base, par, S.stream(s, "p2", j, 5))
        T.check(null <= MAX_NULL, "size")
        T.check(hit >= MIN_HIT, "resolution")
    return T


# ------------------------------------------------------------------ P1: established testing with the same budget

def through_gate(s, eps, rest, par, rng):
    """The policy of (eps, rest) built a second time on the same traces: candidates first, then a gate that admits all."""
    if s == "S1":                                                     # candidate cycles from the first trigger to the end
        act = []
        for T, a in zip(eps[0], eps[2]):
            cand = [] if a < 0 else sorted({a, *(int(t) for t in rng.integers(a, max(T, a + 1), 3))}, reverse=True)
            gate = [True] * len(cand)
            act.append(min((t for t, g in zip(cand, gate) if g), default=-1))
        return [eps[0], eps[1], act], rest
    if s == "S2":                                                     # candidate components
        rows = []
        for row in eps[1]:
            cand = [i for i, r in enumerate(row) if r]
            admitted = {i for i, g in zip(cand, [True] * len(cand)) if g}
            rows.append([int(i in admitted) for i in range(len(row))])
        return [eps[0], rows], rest
    if s == "S4":                                                     # candidate inspections: measured level at or above M
        rows = []
        for row in eps[1]:
            gate = {t: True for t, v in enumerate(row) if v >= par["M"]}
            rows.append([v if gate.get(t, True) else par["M"] - 1 for t, v in enumerate(row)])
        return [eps[0], rows, eps[2]], rest
    cand = [rest[0] * m for m in (3, 2, 1)]                           # candidate ages of S3 and S5
    return eps, [min(a for a, g in zip(cand, [True] * 3) if g)]


def p1(F, s, stage, budget, j=10, par=None):
    T, par = Tally(), par or S.setting(s, j)
    rng = S.stream(s, "p1", j, S.STAGES[s].index(stage))
    if stage == "account":
        fn, m = F[f"{s}_account"], N_EP[s]
        while T.runs < budget:
            args = S.account_args(s, rng, par, n=5)[int(rng.integers(2))]
            eps, rest = [list(e) for e in args[:m]], list(args[m:-1])
            up = {**par, **{k: 3 * par[k] for k in COST_KEYS[s]}}
            more = {**par, FAIL_KEY[s]: par[FAIL_KEY[s]] + 1}
            passed, through = through_gate(s, eps, rest, par, rng)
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
    elif stage == "control":
        fn, k = F[f"{s}_control"], 0
        while T.runs < budget:
            sc, el, _ = S.control_args(s, rng, par)
            idx, kind, seed = [i for i, v in enumerate(el) if v > 0], k % 6, int(rng.integers(2 ** 31))
            if kind == 4:                                             # equal scores
                sc = [1.0] * len(sc)
            if kind == 5:                                             # one eligible opportunity
                idx = [idx[int(rng.integers(len(idx)))]]
                el = [int(i == idx[0]) for i in range(len(el))]
            got = T.run(fn, sc, el, np.random.default_rng(seed), par)
            if got is not None:
                T.check(len(got) > 0 and all(0 <= i < len(sc) and el[i] > 0 for i in got), "not_eligible")
                T.check(s == "S4" or len(set(got)) == len(got), "repeated_choice")
                T.check(s == "S5" or len(got) == (min(CHOICES[s], len(idx)) if s != "S4" else 2), "wrong_number")
                T.check(s != "S5" or len(got) == max(1, sum(sc[i] >= par["cut"] for i in idx)), "wrong_number")
                T.check(not (s == "S5" and kind == 4) or sorted(got) == idx, "rule_not_applied")
            if kind == 0 and T.runs < budget:
                again = T.run(fn, sc, el, np.random.default_rng(seed), par)
                T.check(got is None or again is None or tuple(got) == tuple(again), "not_reproducible")
            k += 1
    elif stage == "accept":
        fn, names, k = F[f"{s}_accept"], GATES[s], 0
        while T.runs < budget:
            g, side = k % len(names), ("inside", "outside", "equal")[(k // len(names)) % 3]
            if side == "equal":
                y, p, q = exact_case(s, names[g], par)
            else:
                (y, p), q = boundary_case(s, names[g], side == "inside", rng, par), par
            got = T.run(fn, y, p, q)
            T.check(got is None or bool(got[g]) == (side != "outside"), f"boundary_{side}")
            k += 1
            if f"{s}_predict" in F and T.runs < budget:
                v = T.run(F[f"{s}_predict"], S.predict_state(s, rng), par)
                T.check(v is None or bool(np.isfinite(v) and v >= 0), "finite")
    else:
        base = rng.normal(0, 1, (S.POOLS[s], 3 if s in ("S2", "S5") else 1))
        null, hit = trials(T, F, s, base - base.mean(axis=0), par, rng, a_a=True)
        T.check(null <= MAX_NULL, "known_null")
        T.check(hit >= MIN_HIT, "known_effect")
    return T


def run_both(F, s, stage, j=10, par=None, geometry=None):
    b = p2(F, s, stage, j, par, geometry)
    a = p1(F, s, stage, b.runs, j, par)
    assert a.runs == b.runs, (s, stage, a.runs, b.runs)
    return {"p1": sorted(set(a.bad)), "p2": sorted(set(b.bad)), "runs": b.runs, "warnings": {x: b.warn.count(x) for x in sorted(set(b.warn))}}
