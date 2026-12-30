"""Random inputs, studies and expected values for the evaluators S6 to S8 (protocol Amendment 1, item N12).

`evaluators.py` was written by a second programmer from ../SPEC.md and is the only code that is mutated. The functions
`expected_*` below are separate programs written from the same text by the author of the checks.
"""
import math

import numpy as np
from scipy.stats import t as student_t

import evaluators as EV

ROOT_SEED = 2711000000
PURPOSE = {"setting": 1, "study": 2, "input": 3, "e": 4, "c": 5, "plus": 6, "agree": 7}
SYSTEMS, STAGES = ("S6", "S7", "S8"), ("account", "accept")
FUNCS = {(s, g): [f"{s}_{g}"] + (["S8_predict"] if (s, g) == ("S8", "accept") else []) for s in SYSTEMS for g in STAGES}
REFERENCE = {f: getattr(EV, f) for v in FUNCS.values() for f in v}
POOLS, EPISODES, LEVEL = 40, 8, 0.75                                   # pools per study, episodes per pool, decision level of S8_predict
GATES = {"S6": ("g_mae", "g_out", "g_conc"), "S7": ("g_rsd", "g_bias", "g_slope"), "S8": ("g_nrmse", "g_max", "g_corr")}
FAIL_KEY = {"S6": "cc", "S7": "cf", "S8": "cf"}
COST_KEYS = {"S6": ("cc", "co", "cd"), "S7": ("cf", "co", "cd"), "S8": ("cs", "cu", "cf", "cl")}
N_EP = {"S6": 2, "S7": 1, "S8": 1}                                     # leading per-episode arguments
POLICY = {"S6": (8.0, 14.0), "S7": (25.0, 45.0), "S8": (1, 2)}


def stream(s, purpose, *key):
    return np.random.default_rng([ROOT_SEED, int(s[1]), PURPOSE[purpose], *key])


def params(s, rng):
    u = rng.uniform
    if s == "S6":
        return dict(H=100.0, scale=u(14, 22), shop=u(8, 14), cc=u(6, 12), co=u(1.5, 3.5), cd=u(0.5, 2.0), g_mae=u(0.08, 0.2), tol=u(0.2, 0.3), g_out=u(0.05, 0.2), g_conc=u(0.75, 0.92))
    if s == "S7":
        return dict(H=100.0, eta=u(18, 26), beta=u(1.8, 2.8), rho=u(0.2, 0.6), K=int(rng.integers(2, 5)), cf=u(2, 5), co=u(4, 9), cd=u(0.5, 1.5), dr=u(0.5, 1.5), do=u(1.5, 3.0),
                    g_rsd=u(0.35, 0.7), g_bias=u(0.03, 0.1), g_slope=u(0.08, 0.25))
    return dict(H=100.0, scale=u(25, 40), T=u(20, 30), theta=u(12, 20), cs=u(2, 5), cu=u(1, 3), cf=u(1, 3), cl=u(0.4, 1.4), eta=u(25, 40), beta=u(1.8, 3), w=u(0.3, 0.7),
                g_nrmse=u(0.08, 0.2), g_max=u(0.2, 0.45), g_corr=u(0.75, 0.93))


def setting(s, j):
    return params(s, stream(s, "setting", j))


def account_args(s, rng, par, n=EPISODES):
    """Arguments of the accounting function for the two policies on the same traces."""
    if s == "S6":
        life, fix = (par["scale"] * rng.weibull(2.2, (n, 60))).tolist(), rng.uniform(2, par["shop"], (n, 60)).tolist()
        return tuple((life, fix, a, par) for a in POLICY[s])
    if s == "S7":
        u = rng.uniform(1e-6, 1, (n, 80)).tolist()
        return tuple((u, a, par) for a in POLICY[s])
    life = (par["scale"] * rng.weibull(2.2, (n, 4, 60))).tolist()
    return tuple((life, a, par) for a in POLICY[s])


def accept_args(s, rng, par, n=40):
    """Targets and predictions whose error lies around the limits."""
    if s == "S8":
        y = rng.uniform(0, 14, n)
        return y.tolist(), (y + rng.normal(0, rng.uniform(0.02, 0.25) * 14, n) + rng.normal(0, 0.03) * 14).tolist()
    y = 2 + rng.gamma(3, 2, n)
    noise = rng.uniform(0.02, 0.25) * y if s == "S6" else rng.uniform(0.1, 0.8) * y.std()
    return y.tolist(), (y * (1 + rng.normal(0, 0.06)) + rng.normal(0, 1, n) * noise).tolist()


def predict_state(rng):
    return rng.uniform(0, 30, 4).tolist()


# ---------------------------------------------------------------- separate programs from the specification

def expected_account(s, *args):
    par, H = args[-1], args[-1]["H"]
    cost, fails, third = 0.0, 0, 0.0 if s == "S6" else 0
    if s == "S6":
        life, fix, tau = args[:3]
        for lives, shop in zip(life, fix):
            begin, other = 0.0, 0.0                                    # start of the run, time at which the other unit is ready
            for run, x in enumerate(lives):
                plan = begin + tau if other <= begin + tau else other
                broke = begin + x <= plan
                stop = begin + x if broke else plan
                if stop > H:
                    break
                cost += par["cc"] if broke else par["co"]
                fails += int(broke)
                takeover = stop if other <= stop else other
                third += min(takeover, H) - stop
                if takeover >= H:
                    break
                begin, other = takeover, takeover + shop[run]
        return cost + par["cd"] * third, fails, third
    if s == "S7":
        u, every = args[:2]
        for draws in u:
            plans, now, age, since = [every * i for i in range(1, int(H / every) + 2) if every * i < H], 0.0, 0.0, 0
            for z in draws:
                x = par["eta"] * ((age / par["eta"]) ** par["beta"] - math.log(z)) ** (1 / par["beta"]) - age
                if now + x <= (plans[0] if plans else H):
                    now, fails, since, cost = now + x, fails + 1, since + 1, cost + par["cf"]
                    if since < par["K"]:
                        age, cost = age + par["rho"] * x, cost + par["cd"] * par["dr"]
                        continue
                elif plans:
                    now = plans.pop(0)
                else:
                    break
                third, age, since, cost = third + 1, 0.0, 0, cost + par["co"] + par["cd"] * par["do"]
        return cost, fails, third
    life, m = args[:2]
    for units in life:
        n, last = len(units), 0.0
        born, num = [0.0] * n, [0] * n
        while True:
            dead = [born[i] + units[i][num[i]] for i in range(n)]
            when = min(sorted(dead)[m - 1], last + par["T"])
            if when > H:
                late = [d for d in dead if d <= H]
                fails, cost = fails + len(late), cost + sum(par["cf"] + par["cl"] * (H - d) for d in late)
                break
            cost += par["cs"]
            for i in range(n):
                if dead[i] <= when:
                    fails, cost = fails + 1, cost + par["cf"] + par["cl"] * (when - dead[i])
                elif when - born[i] < par["theta"]:
                    continue
                third, cost, born[i], num[i] = third + 1, cost + par["cu"], when, num[i] + 1
            last = when
    return cost, fails, third


def metric(name, y, p, par):
    """Value of one acceptance metric; None if it is not defined."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    if name == "g_mae":
        return np.abs(e).mean() / y.mean()
    if name == "g_out":
        return (np.abs(e) > par["tol"] * y).sum() / len(y)
    if name == "g_conc":
        i, j = np.triu_indices(len(y), 1)
        a, b = np.sign(y[i] - y[j]), np.sign(p[i] - p[j])
        return float((a * b > 0).sum() + 0.5 * ((a != 0) & (b == 0)).sum()) / (a != 0).sum()
    if name == "g_rsd":
        return np.sqrt((e ** 2).mean() / ((y - y.mean()) ** 2).mean())
    if name == "g_bias":
        return abs(e.mean()) / y.mean()
    if name in ("g_slope", "g_corr"):
        if np.ptp(p) == 0:
            return None
        a, b = y - y.mean(), p - p.mean()
        return (a * b).sum() / ((b * b).sum() if name == "g_slope" else np.sqrt((a * a).sum() * (b * b).sum()))
    return (np.sqrt((e ** 2).mean()) if name == "g_nrmse" else np.abs(e).max()) / np.ptp(y)


def expected_accept(s, y, p, par):
    out = []
    for g in GATES[s]:
        v = metric(g, y, p, par)
        out.append(v is not None and bool(v >= par[g] if g in ("g_conc", "g_corr") else 1 - par[g] <= v <= 1 + par[g] if g == "g_slope" else v <= par[g]))
    return tuple(out)


def expected_predict(state, par):
    a = np.sort(np.asarray(state, float))
    q = 1 - np.exp((a / par["eta"]) ** par["beta"] - ((a + par["T"]) / par["eta"]) ** par["beta"])
    q = np.sort(q)
    return float(par["w"] * q[-1] + (1 - par["w"]) * q[:-1].mean())


# ---------------------------------------------------------------- studies

class EvaluatorError(Exception):
    """An error raised by a function under test, or output with which a study cannot go on."""


def guard(F):
    def wrap(f):
        def g(*a):
            try:
                return f(*a)
            except Exception as e:                                     # noqa: BLE001
                raise EvaluatorError(type(e).__name__) from e
        return g
    return {k: wrap(v) for k, v in F.items()}


def build_study(s, k):
    rng = stream(s, "study", k)
    par = params(s, rng)
    d = {"par": par, "acc": [account_args(s, rng, par) for _ in range(POOLS)], "acp": [accept_args(s, rng, par) for _ in range(3)]}
    d["states"] = [predict_state(rng) for _ in range(20)] if s == "S8" else []
    return d


def study(s, F, d, stage):
    """Decisions of one study: sign and significance of the cost contrast, or all acceptance and threshold decisions."""
    if stage == "account":
        x = []
        for a, b in d["acc"]:
            v = [F[f"{s}_account"](*args) for args in (a, b)]
            if not np.isfinite([float(z) for t in v for z in t]).all():
                raise EvaluatorError("no finite cost")
            x.append((float(v[1][0]) - float(v[0][0])) / (EPISODES * d["par"]["H"]))
        x = np.array(x)
        sd = x.std(ddof=1)
        t = abs(x.mean()) / (sd / np.sqrt(POOLS)) if sd > 0 else (np.inf if x.mean() != 0 else 0.0)
        return int(np.sign(np.round(x.mean(), 12))), bool(t > student_t.ppf(0.975, POOLS - 1))
    out = [bool(v) for y, p in d["acp"] for v in F[f"{s}_accept"](y, p, d["par"])]
    return tuple(out + [bool(F["S8_predict"](st, d["par"]) >= LEVEL) for st in d["states"]])


def random_input(s, fn, rng):
    par = params(s, rng)
    if fn.endswith("account"):
        return account_args(s, rng, par, n=3)[int(rng.integers(2))]
    if fn.endswith("accept"):
        return (*accept_args(s, rng, par, n=20), par)
    return predict_state(rng), par


def expected(s, fn, args):
    return expected_account(s, *args) if fn.endswith("account") else expected_accept(s, *args) if fn.endswith("accept") else expected_predict(*args)
