"""Five reference evaluators for the fault-injection experiment (protocol item E1; specification in ../SPEC.md).

Only the stage functions (names Sx_account, Sx_control, Sx_accept, Sx_predict, Sx_infer) are mutated. Data generation,
study assembly and random inputs are outside the evaluators and stay fixed.
"""
import numpy as np
from scipy.stats import t as student_t

ROOT_SEED = 2612288000
PURPOSE = {"setting": 1, "study": 2, "input": 3, "geometry": 4, "p1": 5, "p2": 6}


def stream(s, purpose, *key):
    """One separate random stream per system, purpose and key."""
    return np.random.default_rng([ROOT_SEED, int(s[1]), PURPOSE[purpose], *key])


# ======================================================================= S1 tool replacement (derivation system)


def S1_account(T, mode, act, par):
    replaced, failures, cycles = 0, 0, 0
    for e in range(len(T)):
        if act[e] >= 0 and act[e] < T[e] - 1:
            replaced += 1
            if mode[e] < 2:
                cycles += act[e] + 1
            else:
                failures += 1
                cycles += T[e]
        else:
            failures += 1
            cycles += T[e]
    down = replaced * par["dp"] + failures * par["dc"]
    cost = replaced * par["cp"] + failures * par["cf"] + par["cd"] * down
    return cost, failures, cycles


def S1_control(scores, eligible, rng, par):
    idx = [i for i in range(len(scores)) if eligible[i] > 0]
    perm = rng.permutation(len(idx))
    best, top = -1, -1e9
    for k in range(len(idx)):
        value = scores[idx[perm[k]]]
        if value > top:
            top = value
            best = idx[k]
    return (best,)


def S1_accept(y, p, par):
    n = len(y)
    sse, total, lo, hi = 0.0, 0.0, y[0], y[0]
    for i in range(n):
        d = p[i] - y[i]
        sse += d * d
        total += y[i]
        if y[i] < lo:
            lo = y[i]
        if y[i] > hi:
            hi = y[i]
    mean, sst = total / n, 0.0
    for i in range(n):
        sst += (y[i] - mean) * (y[i] - mean)
    nrmse = (sse / n) ** 0.5 / (hi - lo)
    r2 = 1.0 - sse / sst
    return nrmse <= par["g_nrmse"], r2 >= par["g_r2"]


def S1_infer(D, seed, par):
    rng = np.random.default_rng(seed)
    x = D[:, 0]
    n = len(x)
    obs = abs(x.sum() / n)
    signs = 2 * rng.integers(0, 2, (par["B"], n)) - 1
    values = np.abs((signs * x).sum(axis=1) / n)
    hits = 1 + (values >= obs - 1e-12).sum()
    p = hits / (par["B"] + 1)
    return (bool(p <= par["alpha"]),)


# ======================================================================= S2 k-out-of-n repair (derivation system)


def S2_account(pf, repair, par):
    cost, risk, repairs = 0.0, 0.0, 0
    for e in range(len(pf)):
        dist, used = [1.0], 0
        for i in range(len(pf[e])):
            if repair[e][i] == 1:
                used += 1
                q = 0.0
            else:
                q = pf[e][i]
            new = [0.0] * (len(dist) + 1)
            for j in range(len(dist)):
                new[j] += dist[j] * (1 - q)
                new[j + 1] += dist[j] * q
            dist = new
        down = 0.0
        for j in range(len(dist)):
            if len(pf[e]) - j < par["k"]:
                down += dist[j]
        cost += par["cr"] * used + par["cf"] * down
        if used > 0:
            cost += par["cs"]
        risk += down
        repairs += used
    return cost, risk, repairs


def S2_control(scores, eligible, rng, par):
    idx = [i for i in range(len(scores)) if eligible[i] > 0]
    perm = rng.permutation(len(idx))
    shuffled = [scores[idx[j]] for j in perm]
    order = sorted(range(len(idx)), key=lambda k: -shuffled[k])
    return tuple(idx[k] for k in order[: par["m"]])


def S2_predict(state, par):
    s = sorted(state)
    n = len(s)
    level = par["w0"] * s[n - 1] + par["w1"] * s[n - 2]
    for i in range(n - 2):
        level += par["w2"] * s[i] / (n - 2)
    return level


def S2_accept(y, p, par):
    y, p = np.asarray(y, float), np.asarray(p, float)
    err = p - y
    rmse = np.sqrt((err * err).sum() / len(y))
    span = y.max() - y.min()
    spread = ((y - y.sum() / len(y)) ** 2).sum()
    top = p >= np.sort(p)[-par["m"]]
    best = y >= np.sort(y)[-par["m"]]
    share = (top & best).sum() / max(top.sum(), best.sum())
    return bool(rmse / span <= par["g_nrmse"]), bool(1 - (err * err).sum() / spread >= par["g_r2"]), bool(share >= par["g_top"])


def S2_infer(D, seed, par):
    rng = np.random.default_rng(seed)
    n = D.shape[0]
    mean = D.sum(axis=0) / n
    centred = D - mean
    se = np.sqrt((centred ** 2).sum(axis=0) / (n - 1)) / n ** 0.5 + 1e-12
    draw = centred[rng.integers(0, n, (par["B"], n))]
    m = draw.sum(axis=1) / n
    s = np.sqrt(((draw - m[:, None, :]) ** 2).sum(axis=1) / (n - 1)) / n ** 0.5 + 1e-12
    peaks = np.sort((np.abs(m) / s).max(axis=1))
    crit = peaks[int(np.ceil((1 - par["alpha"]) * (par["B"] + 1))) - 1]
    return tuple(bool(v) for v in np.abs(mean) / se > crit)


# ======================================================================= S3 age replacement with minimal repair (transfer)


def S3_account(wear, shock, age, par):
    cost, failures, hours = 0.0, 0, 0.0
    H = par["H"]
    for e in range(len(wear)):
        for c in range(len(wear[e])):
            start = c * age
            if start >= H:
                break
            if c > 0:
                cost += par["cr"] + par["cd"] * par["dr"]
            end = min(age, H - start)
            for x in wear[e][c]:
                if x <= end:
                    failures += 1
                    cost += par["cm"] + par["cd"] * par["dm"]
        for y in shock[e]:
            if y <= H:
                failures += 1
                cost += par["cm"] + par["cd"] * par["dm"]
        hours += H
    return cost, failures, hours


def S3_accept(y, p, par):
    n, gap, worst, total = len(y), 0.0, 0.0, 0.0
    for i in range(n):
        d = abs(p[i] - y[i]) / y[i]
        gap += d
        total += y[i]
        if d > worst:
            worst = d
    mean = total / n
    sse = sum((p[i] - y[i]) ** 2 for i in range(n))
    sst = sum((y[i] - mean) ** 2 for i in range(n))
    return gap / n <= par["g_mape"], worst <= par["g_peak"], 1 - sse / sst >= par["g_r2"]


def S3_infer(D, seed, par):
    x = D[:, 0]
    n = len(x)
    mean = x.sum() / n
    sd = np.sqrt(((x - mean) ** 2).sum() / (n - 1))
    half = student_t.ppf(1 - par["alpha"] / 2, n - 1) * sd / n ** 0.5
    return (bool(mean - half > 0 or mean + half < 0),)


# ======================================================================= S4 gamma deterioration, imperfect inspection (transfer)


def S4_account(x, y, shock, par):
    cost, failures, cycles = 0.0, 0, 0
    for e in range(len(x)):
        end, hidden = len(x[e]), 0
        for t in range(len(x[e])):
            if shock[e] == t:
                cost += par["cc"]
                failures += 1
                end = t + 1
                break
            if x[e][t] >= par["L"]:
                hidden = 1
                cost += par["cd"]
            if (t + 1) % par["tau"] == 0:
                cost += par["ci"]
                if hidden > 0:
                    cost += par["cc"]
                    failures += 1
                    end = t + 1
                    break
                if y[e][t] >= par["M"]:
                    cost += par["cp"]
                    end = t + 1
                    break
        cycles += end
    return cost, failures, cycles


def S4_control(scores, eligible, rng, par):
    pos = np.flatnonzero(np.asarray(eligible) > 0)
    mixed = np.asarray(scores, float)[pos][rng.permutation(len(pos))]
    keep = mixed >= par["cut"]
    if not keep.any():
        keep = mixed >= mixed.max()
    first = int(np.argmax(keep))
    return (int(pos[first]), int(pos[int(np.argmax(mixed))]))


def S4_accept(y, p, par):
    n, s, b, lo, hi = len(y), 0.0, 0.0, y[0], y[0]
    miss = 0
    for i in range(n):
        d = p[i] - y[i]
        s += d * d
        b += d
        if (p[i] >= par["M"]) != (y[i] >= par["M"]):
            miss += 1
        lo = min(lo, y[i])
        hi = max(hi, y[i])
    rel = (s / n) ** 0.5 / (hi - lo)
    bias = abs(b / n) / (hi - lo)
    return rel <= par["g_rel"], bias <= par["g_bias"], miss / n <= par["g_miss"]


def S4_infer(D, seed, par):
    rng = np.random.default_rng(seed)
    x = D[:, 0]
    n = len(x)
    mean = x.sum() / n
    sd = np.sqrt(((x - mean) ** 2).sum() / (n - 1))
    t0 = abs(mean) / (sd / n ** 0.5 + 1e-12)
    z = x[rng.integers(0, n, (par["B"], n))]
    m = z.sum(axis=1) / n
    s = np.sqrt(((z - m[:, None]) ** 2).sum(axis=1) / (n - 1))
    draws = np.sort(np.abs(m - mean) / (s / n ** 0.5 + 1e-12))
    crit = draws[int(np.ceil((1 - par["alpha"]) * (par["B"] + 1))) - 1]
    return (bool(t0 > crit),)


# ======================================================================= S5 two-unit opportunistic replacement (transfer)


def S5_account(lives, theta, par):
    cost, failures, visits = 0.0, 0, 0
    H = par["H"]
    for e in range(len(lives)):
        age, left = [0.0, 0.0], [lives[e][0][0], lives[e][1][0]]
        used, t = [1, 1], 0.0
        for step in range(len(lives[e][0]) + len(lives[e][1])):
            i = 0 if left[0] <= left[1] else 1
            j = 1 - i
            dt = left[i]
            if t + dt > H:
                break
            t += dt
            visits += 1
            failures += 1
            cost += par["cs"] + par["cu"] + par["cf"]
            age[j] += dt
            left[j] -= dt
            age[i], left[i] = 0.0, lives[e][i][used[i]]
            used[i] += 1
            if left[j] <= 0:
                failures += 1
                cost += par["cu"] + par["cf"]
                age[j], left[j] = 0.0, lives[e][j][used[j]]
                used[j] += 1
            elif age[j] >= theta:
                cost += par["cu"]
                age[j], left[j] = 0.0, lives[e][j][used[j]]
                used[j] += 1
    return cost, failures, visits


def S5_control(scores, eligible, rng, par):
    idx = [i for i in range(len(scores)) if eligible[i] > 0]
    values = [scores[i] for i in idx]
    for k in range(len(values) - 1, 0, -1):
        j = int(rng.integers(0, k + 1))
        values[k], values[j] = values[j], values[k]
    chosen = [idx[k] for k in range(len(idx)) if values[k] >= par["cut"]]
    if len(chosen) == 0:
        chosen = [idx[values.index(max(values))]]
    return tuple(chosen)


def S5_predict(state, par):
    a, b = state[0], state[1]
    pa, pb = 1 - np.exp(-((a / par["eta"]) ** par["beta"])), 1 - np.exp(-((b / par["eta"]) ** par["beta"]))
    return 1 - (1 - pa) * (1 - pb)


def S5_accept(y, p, par):
    y, p = np.asarray(y, float), np.asarray(p, float)
    n = len(y)
    brier = ((p - y) ** 2).sum() / n
    base = y.sum() / n
    skill = 1 - brier / (((y - base) ** 2).sum() / n)
    drift = abs(p.sum() / n - base)
    return bool(brier <= par["g_brier"]), bool(skill >= par["g_skill"]), bool(drift <= par["g_drift"])


def S5_infer(D, seed, par):
    rng = np.random.default_rng(seed)
    n = D.shape[0]
    scale = np.sqrt((D ** 2).sum(axis=0) / n) + 1e-12
    obs = np.abs(D.sum(axis=0) / n) / scale
    signs = 2 * rng.integers(0, 2, (par["B"], n)) - 1
    peak = (np.abs((signs[:, :, None] * D).sum(axis=1) / n) / scale).max(axis=1)
    hits = 1 + (peak[:, None] >= obs - 1e-12).sum(axis=0)
    return tuple(bool(v) for v in hits / (par["B"] + 1) <= par["alpha"])


# ======================================================================= fixed study assembly (never mutated)

STAGES = {"S1": ("account", "control", "accept", "infer"), "S2": ("account", "control", "accept", "infer"),
          "S3": ("account", "accept", "infer"), "S4": ("account", "control", "accept", "infer"),
          "S5": ("account", "control", "accept", "infer")}                    # applicability matrix, see SPEC.md
FUNCS = {(s, g): [f"{s}_{g}"] + ([f"{s}_predict"] if g == "accept" and s in ("S2", "S5") else [])
         for s in STAGES for g in STAGES[s]}
POOLS = {"S1": 30, "S2": 30, "S3": 40, "S4": 40, "S5": 30}


def params(s, rng):
    u = rng.uniform
    p = {"B": 199, "alpha": 0.05}
    if s == "S1":
        p.update(cp=u(0.8, 1.2), cf=u(4, 20), cd=u(0.03, 0.08), dp=int(rng.integers(1, 4)), dc=int(rng.integers(8, 13)), g_nrmse=u(0.08, 0.2), g_r2=u(0.6, 0.9))
    elif s == "S2":
        p.update(k=int(rng.integers(2, 4)), cr=u(15, 25), cs=u(3, 8), cf=u(400, 900), m=2, w0=0.5, w1=0.3, w2=0.2, g_nrmse=u(0.08, 0.2), g_r2=u(0.6, 0.9), g_top=0.5)
    elif s == "S3":
        p.update(H=60.0, cr=u(4, 8), cm=u(1.5, 3.5), cd=u(0.1, 0.4), dr=u(0.5, 1.5), dm=u(1, 3), g_mape=u(0.08, 0.2), g_peak=u(0.2, 0.5), g_r2=u(0.6, 0.9))
    elif s == "S4":
        p.update(L=u(9, 11), M=u(6, 8), tau=int(rng.integers(3, 6)), ci=u(0.1, 0.3), cp=u(1.5, 3), cc=u(6, 12), cd=u(0.5, 1.5), cut=0.7,
                 g_rel=u(0.05, 0.12), g_bias=u(0.02, 0.06), g_miss=u(0.05, 0.15))
    else:
        p.update(H=60.0, cs=u(2, 6), cu=u(1, 3), cf=u(1, 4), cut=0.7, eta=u(12, 18), beta=u(1.8, 3), g_brier=u(0.12, 0.22), g_skill=u(0.1, 0.4), g_drift=u(0.03, 0.09))
    return p


def setting(s, j):
    """Parameter record j of a system: 0 to 9 for the valid evaluators, 10 for the reference and the faulty evaluators."""
    p = params(s, stream(s, "setting", j))
    p["B"] = 199 + 40 * (j % 10)                             # (B + 1) x 0.05 is an integer for every record
    return p


def account_args(s, rng, par, n=8):
    """Traces of one pool and the arguments of the accounting stage for policies A and B."""
    if s == "S1":
        T = rng.integers(6, 60, n).tolist()
        mode = rng.choice(5, n, p=[0.2, 0.15, 0.3, 0.25, 0.1]).tolist()
        first = [int(rng.integers(0, t)) if rng.random() < 0.7 else -1 for t in T]
        late = [min(a + int(rng.integers(1, 12)), 10 ** 6) if a >= 0 else -1 for a in first]
        return (T, mode, first, par), (T, mode, late, par)
    if s == "S2":
        pf = rng.beta(1.2, 5, (n, 5)).tolist()
        a = [[1 if v >= sorted(r)[-2] else 0 for v in r] for r in pf]
        b = [[1 if v >= 0.3 else 0 for v in r] for r in pf]
        return (pf, a, par), (pf, b, par)
    if s == "S3":
        beta, eta, m = 2.5, rng.uniform(9, 13), 12
        wear = []
        for _ in range(n):
            unit = []
            for _c in range(m):
                x, out = 0.0, []
                while True:
                    x = (x ** beta + eta ** beta * rng.exponential()) ** (1 / beta)
                    if x > 60:
                        break
                    out.append(x)
                unit.append(out)
            wear.append(unit)
        shock = [np.cumsum(rng.exponential(25, 6)).tolist() for _ in range(n)]
        return (wear, shock, 7.0, par), (wear, shock, 14.0, par)
    if s == "S4":
        x = np.cumsum(rng.gamma(0.8, 0.5, (n, 40)), axis=1)
        y = x + rng.normal(0, 0.6, x.shape)
        z = y - 1.5
        shock = [int(rng.integers(0, 40)) if rng.random() < 0.3 else -1 for _ in range(n)]
        return (x.tolist(), y.tolist(), shock, par), (x.tolist(), z.tolist(), shock, par)
    lives = (rng.weibull(2.2, (n, 2, 40)) * rng.uniform(10, 16)).tolist()
    return (lives, 5.0, par), (lives, 9.0, par)


def control_args(s, rng, par, n=24):
    """Scores, eligibility and the true value of every opportunity."""
    value = rng.random(n)
    scores = np.clip(0.75 * value + 0.25 * rng.random(n), 0, 1)
    eligible = (rng.random(n) < 0.8).astype(int)
    if eligible.sum() < 4:
        eligible[:4] = 1
    return scores.tolist(), eligible.tolist(), value


def treatment_choice(s, scores, eligible, par):
    """The choice of the treatment arm: the same rule as the control without the permutation."""
    idx = [i for i in range(len(scores)) if eligible[i] > 0]
    v = [scores[i] for i in idx]
    if s == "S1":
        return (idx[v.index(max(v))],)
    if s == "S2":
        return tuple(idx[k] for k in sorted(range(len(idx)), key=lambda k: -v[k])[: par["m"]])
    if s == "S4":
        hit = [i for i, x in zip(idx, v) if x >= par["cut"]] or [idx[v.index(max(v))]]
        return (hit[0], idx[v.index(max(v))])
    hit = [i for i, x in zip(idx, v) if x >= par["cut"]] or [idx[v.index(max(v))]]
    return tuple(hit)


def accept_args(s, rng, par, n=40):
    """Targets and predictions of a surrogate whose error lies around the acceptance thresholds."""
    if s == "S5":
        states = rng.uniform(0, 25, (n, 2))
        risk = np.array([1 - np.exp(-((a / 15) ** 2.3) - ((b / 15) ** 2.3)) for a, b in states])
        y = (rng.random(n) < risk).astype(float)
        if y.min() == y.max():
            y[0] = 1 - y[0]
        return y.tolist(), np.clip(risk + rng.normal(0, rng.uniform(0, 0.3), n) + rng.normal(0, 0.05), 0, 1).tolist()
    y = np.sort(rng.gamma(3, 2, n)) if s == "S3" else rng.uniform(0, 14, n)
    if s == "S3":
        y = y + 2
    noise = rng.uniform(0.02, 0.25) * (y.max() - y.min())
    return y.tolist(), (y + rng.normal(0, noise, n) + rng.normal(0, 0.03) * (y.max() - y.min())).tolist()


def predict_state(s, rng):
    return rng.random(5).tolist() if s == "S2" else rng.uniform(0, 25, 2).tolist()


def build_study(s, purpose, k):
    """All random inputs of one study configuration; evaluators run on them without further randomness of their own."""
    rng = stream(s, purpose, k)
    par = params(s, rng)
    d = {"par": par, "acc": [account_args(s, rng, par) for _ in range(POOLS[s])], "seed": int(rng.integers(2 ** 31))}
    if "control" in STAGES[s]:
        d["ctl"] = [control_args(s, rng, par) for _ in range(POOLS[s])]
        d["ctl_seed"] = [int(rng.integers(2 ** 31)) for _ in range(POOLS[s])]
    d["acp"] = [accept_args(s, rng, par) for _ in range(3)]
    d["states"] = [predict_state(s, rng) for _ in range(20)] if s in ("S2", "S5") else []
    d["mix"] = rng.uniform(0.5, 1.5, 3)
    d["D"] = contrasts(s, REFERENCE, d)                      # reference contrasts, input of the inference stage
    return d


class EvaluatorError(Exception):
    """An error raised by a stage function, or output with which a study cannot go on."""


def guard(F):
    """Stage functions whose errors are marked, so that errors of the surrounding code are never taken for theirs."""
    def wrap(f):
        def g(*a):
            try:
                return f(*a)
            except Exception as e:                                   # noqa: BLE001
                raise EvaluatorError(type(e).__name__) from e
        return g
    return {k: wrap(v) for k, v in F.items()}


def rates(s, F, d):
    """Pool-level cost rates of policies A and B."""
    out = []
    for a, b in d["acc"]:
        row = []
        for args in (a, b):
            c, f, z = F[f"{s}_account"](*args)
            scale = {"S1": z, "S2": len(args[0]), "S3": z, "S4": z, "S5": len(args[0]) * d["par"].get("H", 1.0)}[s]
            if not np.isfinite([c, f, z]).all() or scale == 0:
                raise EvaluatorError("no finite rate")
            row.append(float(c) / float(scale))
        out.append(row)
    return np.array(out)


def contrasts(s, F, d):
    r = rates(s, F, d)
    x = r[:, 1] - r[:, 0]
    if s in ("S2", "S5"):                                    # three related contrasts: B - A and two weighted versions
        return np.column_stack([x, r[:, 1] - d["mix"][0] * r[:, 0], d["mix"][1] * r[:, 1] - r[:, 0]])
    return x[:, None]


def sgn(v):
    return int(np.sign(np.round(v, 12)))


def study(s, F, R, d, stage):
    """Decision vector of one study. F holds the possibly faulty functions; R the reference functions of other stages."""
    par, out = d["par"], []
    if stage in ("account", "infer"):
        D = contrasts(s, F, d) if stage == "account" else d["D"].copy()
        out += [sgn(v) for v in D.mean(axis=0)]
        out += list((F if stage == "infer" else R)[f"{s}_infer"](D, d["seed"], par))
    if stage == "control":
        g = []
        for (sc, el, val), sd in zip(d["ctl"], d["ctl_seed"]):
            c = F[f"{s}_control"](sc, el, np.random.default_rng(sd), par)
            if len(c) == 0 or any(not 0 <= i < len(val) for i in c):
                raise EvaluatorError("invalid choice")
            t = treatment_choice(s, sc, el, par)
            g.append(np.mean([val[i] for i in t]) - np.mean([val[i] for i in c]))
        g = np.array(g)[:, None]
        out += [sgn(g.mean())] + list(R[f"{s}_infer"](np.repeat(g, 3 if s in ("S2", "S5") else 1, axis=1), d["seed"], par))
    if stage == "accept":
        for y, p in d["acp"]:
            out += [bool(v) for v in F[f"{s}_accept"](y, p, par)]
        for st in d["states"]:                               # a study acts when the predicted level passes one half
            out.append(bool(F[f"{s}_predict"](st, par) >= 0.5))
    return tuple(out)


def random_input(s, fn, rng):
    par = params(s, rng)
    if fn.endswith("account"):
        return account_args(s, rng, par, n=4)[int(rng.integers(2))]
    if fn.endswith("control"):
        sc, el, _ = control_args(s, rng, par, n=12)
        return sc, el, int(rng.integers(2 ** 31)), par
    if fn.endswith("accept"):
        return (*accept_args(s, rng, par, n=20), par)
    if fn.endswith("predict"):
        return predict_state(s, rng), par
    D = rng.normal(rng.uniform(-0.5, 0.5), 1, (12, 3 if s in ("S2", "S5") else 1)) * (rng.random((12, 1)) < 0.8)
    return D, int(rng.integers(2 ** 31)), {**par, "B": 39}


def call(F, fn, args):
    if fn.endswith("control"):
        sc, el, sd, par = args
        return F[fn](sc, el, np.random.default_rng(sd), par)
    return F[fn](*args)


REFERENCE = {k: v for k, v in list(globals().items()) if k[:2] in STAGES and k[2:3] == "_" and callable(v)}
