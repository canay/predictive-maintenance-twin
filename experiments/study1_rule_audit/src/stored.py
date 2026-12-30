"""Items N1 to N6 of protocol Amendment 1: descriptive analyses of the stored replicates.

    python stored.py run       all replicates of the three scenarios, four processes, results/stored_rows.json
    python stored.py summary   means and bootstrap intervals, results/stored.json
"""
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[1]
RAW = Path(os.environ.get("F08_RAW", ROOT / "experiments/study1_first_replicates/raw"))
OUT = Path(os.environ.get("F08_OUT", RUN))
LOCK = None                                         # the local lock check is not part of the archive
RATIOS, P = (5, 10, 20), 1.1
K = np.array([r + 0.5 for r in RATIOS])
H = np.array([2, 3, 5, 8, 12, 16, 20, 24, 32, 40])
FAMILIES = ["abs_top2", "signed_top", "signed_share", "wear_reset"]
SIZE = [1, 6, 9, 15]                                                   # configurations per family, in the stored order
FAM = np.repeat(np.arange(4), SIZE)
ARMS = ["ungated", "fine", "gate", "matched", "wear", "permuted", "ungated_origsel", "gate_origsel", "ungated_corrsel", "gate_corrsel"]
LABELS = np.array([46, 98, 115, 95, 19]) / 373.0                       # AI4I labels: TWF, OSF, HDF, PWF, RNF
WEAR_LIMITS = np.r_[np.arange(100, 241, 5), 10 ** 6]                   # the last one never acts
AGE_LIMITS = np.r_[np.arange(5, 121), 10 ** 6]


def config_rank():
    """Rank of the configuration names, the last tie rule of V1."""
    sys.path.insert(0, str(ROOT / "experiments/study1_original/src"))
    import run_e5
    ids = [c["id"] for c in run_e5.CONFIGS]
    assert [run_e5.FAMILIES.index(c["family"]) for c in run_e5.CONFIGS] == FAM.tolist()
    return np.argsort(np.argsort(ids))


class Pool:
    def __init__(self, z, tag):
        self.T, self.mode = z[f"T_{tag}"].astype(int), z[f"mode_{tag}"].astype(int)
        self.inc, self.aff, self.E = z[f"inc_{tag}"].astype(int), z[f"mode_{tag}"] < 2, len(z[f"T_{tag}"])
        self.start = np.r_[0, np.cumsum(self.T)[:-1]]
        self.eid = np.repeat(np.arange(self.E), self.T)
        self.near, self.rul, self.wear = z[f"{tag}_near"].astype(int), z[f"{tag}_near_rul"], z[f"{tag}_near_wear"].astype(float)
        c = z[f"{tag}_cand"].astype(int)
        pos = np.searchsorted(self.near, c)
        assert np.array_equal(self.near[pos], c)
        self.c, self.r, self.w = c, self.rul[pos], self.wear[pos]
        self.m = np.unpackbits(z[f"{tag}_masks"], axis=0)[:31].astype(bool)
        self.order = z[f"{tag}_perm_order"].astype(int)
        assert self.m.shape[1] == len(c) == len(self.order)

    def first(self, idx):
        out = np.full(self.E, -1)
        if len(idx):
            e = self.eid[idx]
            new = np.r_[True, e[1:] != e[:-1]]
            out[e[new]] = idx[new] - self.start[e[new]]
        return out

    def gates(self, m):
        return np.stack([[self.first(self.c[m[i] & (self.r <= h)]) for h in H] for i in range(31)])

    def score(self, A, w=None):
        """Cost rates (rows x ratios), early-action burden, actions; optional episode weights."""
        A, w = np.atleast_2d(A), np.ones(self.E) if w is None else w
        act = A >= 0
        good = act & self.aff
        op = (np.where(good, A + 1, self.T) * w).sum(1)
        cost = P * (act * w).sum(1)[:, None] + ((~good) * w).sum(1)[:, None] * K
        late = (np.maximum(self.T - 1 - A - 15, 0) * act * w).sum(1)
        return cost / op[:, None], late / op, act.sum(1)


def best(*keys):
    return int(np.lexsort(tuple(reversed(keys)))[0])


def episode_shuffle(pool, rng):
    """Order of candidate cycles that gives every episode the gate decisions of another episode of the same type."""
    e = pool.eid[pool.c]
    has, first, n = np.unique(e, return_index=True, return_counts=True)
    take = np.arange(len(e))
    for inc in (2, 3, 5):
        q = np.flatnonzero(pool.inc[has] == inc)
        if len(q) < 2:
            continue
        q = q[rng.permutation(len(q))]
        for a, b in zip(q, np.roll(q, 1)):
            take[first[a]:first[a] + n[a]] = first[b] + np.minimum(np.arange(n[a]), n[b] - 1)
    return take


def replicate(job):
    s, r, rank = job
    z = np.load(RAW / f"scenario_{s}/rep_{r:03d}.npz")
    rec, V, E = z["rec"], Pool(z, "val"), Pool(z, "ev")
    base = rec[:, 0] == 0
    hh, rk = np.tile(H, 31), np.repeat(rank, 10)
    out = {"s": s, "r": r, "share": float(E.aff.mean())}

    def stored(arm, fam, ri):
        return np.flatnonzero(base & (rec[:, 1] == RATIOS[ri]) & (rec[:, 2] == ARMS.index(arm)) & (rec[:, 3] == fam))[0]

    act = z["act_ev"].astype(int)
    rate = {("ungated", -1): None}
    for arm, fams in (("ungated", [-1]), ("fine", [-1]), ("gate", range(4)), ("matched", range(4)), ("wear", range(4)), ("permuted", range(4))):
        for f in fams:
            rate[(arm, f)] = [float(E.score(act[stored(arm, f, ri)])[0][0, ri]) for ri in range(3)]
    out["rate"] = {f"{a}|{f}": v for (a, f), v in rate.items()}

    # N1: policies with knowledge that no gate has
    Au, Bu = (np.stack([p.first(p.near[p.rul <= h]) for h in H]) for p in (V, E))
    su = V.score(Au)
    last = [np.stack([np.where(p.aff & (a >= 0), 0, -1) for a in A]) for p, A in ((V, Au), (E, Bu))]
    for p, L in ((V, last[0]), (E, last[1])):                          # last preterminal cycle with predicted life <= h
        for hi, h in enumerate(H):
            idx = p.near[p.rul <= h]
            e = p.eid[idx]
            t = np.full(p.E, -1)
            t[e] = idx - p.start[e]
            L[hi] = np.where(p.aff, t, -1)
    veto = [np.where(p.aff, A, -1) for p, A in ((V, Au), (E, Bu))]
    out["n1"] = {}
    for name, (a, b) in (("veto", veto), ("latest", last)):
        sv, se = V.score(a), E.score(b)
        out["n1"][name] = [float(se[0][best(sv[0][:, ri], sv[1], H), ri]) for ri in range(3)]
    out["n1"]["perfect"] = E.score(np.where(E.aff & (Bu[-1] >= 0), E.T - 2, -1))[0][0].tolist()
    k = [best(su[0][:, ri], su[1], H) for ri in range(3)]
    assert [int(H[i]) for i in k] == [int(rec[stored("ungated", -1, ri), 5]) for ri in range(3)], "ungated selection differs from the stored one"
    out["n1"]["wasted_actions"] = [int(((Bu[i] >= 0) & ~E.aff).sum()) for i in k]

    # N2: wear limit and age limit, wear after cycle t (from 0) is inc (t + 1)
    def limits(p, grid, wear):
        t = np.stack([(np.ceil(g / p.inc).astype(int) if wear else np.full(p.E, g)) - 1 for g in grid])
        return np.where(t < p.T - 1, t, -1)

    out["n2"] = {}
    for name, grid, wear in (("wear_limit", WEAR_LIMITS, True), ("age_limit", AGE_LIMITS, False)):
        a, b = V.score(limits(V, grid, wear))[0], E.score(limits(E, grid, wear))[0]
        i = [best(a[:, ri], -grid) for ri in range(3)]
        out["n2"][name] = {"rate": [float(b[i[ri], ri]) for ri in range(3)], "limit": [int(grid[j]) for j in i],
                           "actions": [int((limits(E, grid, wear)[j] >= 0).sum()) for j in i]}
    LV, LE = limits(V, WEAR_LIMITS, True), limits(E, WEAR_LIMITS, True)
    n = len(WEAR_LIMITS)

    def split(p, L):                                                   # actions, failures, cycles per limit and type
        good = (L >= 0) & p.aff
        return np.stack([[((L >= 0) * (p.inc == q)).sum(1), ((~good) * (p.inc == q)).sum(1), (np.where(good, L + 1, p.T) * (p.inc == q)).sum(1)] for q in (2, 3, 5)])

    tv, te, res = split(V, LV), split(E, LE), []
    for ri in range(3):
        def total(t, j):
            s3 = sum(t[q][:, j[q]] for q in range(3))
            return float((P * s3[0] + K[ri] * s3[1]) / s3[2])
        i0 = best([total(tv, (j, j, j)) for j in range(n)], -WEAR_LIMITS)
        j, val = [i0] * 3, total(tv, (i0,) * 3)
        moved = True
        while moved:
            moved = False
            for q in range(3):
                c = [total(tv, tuple(x if u == q else j[u] for u in range(3))) for x in range(n)]
                b = best(c, -WEAR_LIMITS)
                if c[b] < val - 1e-15:
                    j[q], val, moved = b, c[b], True
        res.append((total(te, tuple(j)), [int(WEAR_LIMITS[x]) for x in j]))
    out["n2"]["wear_limit_by_type"] = {"rate": [x[0] for x in res], "limit": [x[1] for x in res]}

    # N3: equal number of different policies
    GV, GE = V.gates(V.m), E.gates(E.m)
    rng = np.random.default_rng(2712800000 + r + 1000 * s)
    sg_v, sg_e = V.score(GV.reshape(310, -1)), E.score(GE.reshape(310, -1))
    su_e = E.score(Bu)
    out["n3"] = {}

    def table(rows, keys, ev_rate, ri):
        """Distinct validation rows in the order of selection and the evaluation cost of their representatives."""
        order = np.lexsort(tuple(reversed(keys)))
        _, first_at = np.unique(rows[order], axis=0, return_index=True)
        return ev_rate[order[np.sort(first_at)], ri]

    def draws(cost, size, m):
        take = np.sort(np.stack([rng.choice(size, m, replace=False) for _ in range(200)]), axis=1)[:, 0]
        return float(cost[take].mean())

    for f in range(4):
        sel = np.flatnonzero(np.repeat(FAM == f, 10))
        j_of = np.arange(1, SIZE[f] + 1) / (SIZE[f] + 1)
        cuts = np.stack([np.quantile(V.w[V.r <= h], j_of) if np.any(V.r <= h) else np.full(SIZE[f], np.inf) for h in H], axis=1)
        W = [np.stack([p.first(p.c[(p.r <= h) & (p.w >= cuts[j, hi])]) for j in range(SIZE[f]) for hi, h in enumerate(H)]) for p in (V, E)]
        jj, hw = np.repeat(np.arange(SIZE[f]), 10), np.tile(H, SIZE[f])
        sw_v, sw_e = V.score(W[0]), E.score(W[1])
        for ri in range(3):
            b = sel[best(sg_v[0][sel, ri], sg_v[1][sel], hh[sel], rk[sel])]
            st = rec[stored("gate", f, ri)]
            assert (b // 10, H[b % 10]) == (st[4], st[5]), "gate selection differs from the stored one"
            b = best(sw_v[0][:, ri], sw_v[1], hw, jj)
            st = rec[stored("wear", f, ri)]
            assert (hw[b], jj[b]) == (st[5], st[6]), "wear-gate selection differs from the stored one"
            g = table(GV.reshape(310, -1)[sel], (sg_v[0][sel, ri], sg_v[1][sel], hh[sel], rk[sel]), sg_e[0][sel], ri)
            w = table(W[0], (sw_v[0][:, ri], sw_v[1], hw, jj), sw_e[0], ri)
            u = table(Au, (su[0][:, ri], su[1], H), su_e[0], ri)
            m, mu = min(len(g), len(w)), min(len(g), len(u))
            out["n3"][f"{RATIOS[ri]}|{f}"] = {"n_gate": len(g), "n_wear": len(w), "n_ungated": len(u), "gate": draws(g, len(g), m), "wear": draws(w, len(w), m),
                                              "gate_u": draws(g, len(g), mu), "ungated_u": draws(u, len(u), mu)}

    # N4: error of the predicted life where decisions are made
    e = E.eid[E.near]
    err = E.rul - (E.T[e] - 1 - (E.near - E.start[e]))
    out["n4"] = {str(h): {"n": int(q.sum()), "sum": float(err[q].sum()), "sq": float((err[q] ** 2).sum())} for h in (40, 10) for q in [E.aff[e] & (E.rul <= h)]}

    # N5: weights for the five AI4I label shares
    share = np.bincount(E.mode, minlength=5) / E.E
    want = np.where(share > 0, LABELS, 0)
    wt = (want / want.sum() / np.where(share > 0, share, 1))[E.mode]
    out["n5"] = {f"{a}|{f}": [float(E.score(act[stored(a, f, ri)], wt)[0][0, ri]) for ri in range(3)] for (a, f) in rate if a != "permuted"}
    out["empty_modes"] = int((share == 0).sum())

    # N6: shuffles
    rng = np.random.default_rng(2712900000 + r + 1000 * s)
    take = [episode_shuffle(p, rng) for p in (V, E)]
    same = E.gates(E.m[:, E.order])
    QV, QE = V.gates(V.m[:, take[0]]), E.gates(E.m[:, take[1]])
    sq_v, sq_e, ss = V.score(QV.reshape(310, -1)), E.score(QE.reshape(310, -1)), E.score(same.reshape(310, -1))
    out["n6"] = {}
    for f in range(4):
        sel = np.flatnonzero(np.repeat(FAM == f, 10))
        for ri in range(3):
            st = rec[stored("gate", f, ri)]
            at = st[4] * 10 + int(np.flatnonzero(H == st[5])[0])
            b = sel[best(sq_v[0][sel, ri], sq_v[1][sel], hh[sel], rk[sel])]
            out["n6"][f"{RATIOS[ri]}|{f}"] = {"cycle_same_setting": float(ss[0][at, ri]), "episode_same_setting": float(sq_e[0][at, ri]), "episode_selected": float(sq_e[0][b, ri])}
    return out


def pct(c, p, boot):
    v = 100 * (np.asarray(c) - np.asarray(p)) / np.asarray(c)
    return {"mean": float(v.mean()), "ci": np.percentile(v[boot].mean(1), [2.5, 97.5]).tolist(), "sd": float(v.std(ddof=1)), "better": int((v > 0).sum())}


def summary():
    rows = json.loads((RUN / "results/stored_rows.json").read_text(encoding="utf-8"))
    out = {}
    for s in (0, 1, 2):
        q = [x for x in rows if x["s"] == s]
        n = len(q)
        boot = np.random.default_rng(271001).integers(0, n, (10000, n))
        o = {"replicates": n, "share": float(np.mean([x["share"] for x in q])), "empty_modes": sum(x["empty_modes"] for x in q)}
        get = lambda a, ri: [x["rate"][a][ri] for x in q]  # noqa: E731
        for ri, ratio in enumerate(RATIOS):
            t = {"n1": {}, "n2": {}, "n3": {}, "n5": {}, "n6": {}}
            for name in ("veto", "latest", "perfect"):
                v = [x["n1"][name][ri] for x in q]
                t["n1"][name] = {"vs_ungated": pct(get("ungated|-1", ri), v, boot), "vs_wear60": pct(get("wear|1", ri), v, boot)}
            t["n1"]["wasted_actions"] = float(np.mean([x["n1"]["wasted_actions"][ri] for x in q]))
            t["n1"]["wear60_vs_ungated"] = pct(get("ungated|-1", ri), get("wear|1", ri), boot)
            for name in ("wear_limit", "age_limit", "wear_limit_by_type"):
                v = [x["n2"][name]["rate"][ri] for x in q]
                t["n2"][name] = {"vs_ungated": pct(get("ungated|-1", ri), v, boot), "vs_wear60": pct(get("wear|1", ri), v, boot),
                                 "gates_vs_it": {FAMILIES[f]: pct(v, get(f"gate|{f}", ri), boot) for f in range(4)},
                                 "median_limit": np.median([x["n2"][name]["limit"][ri] for x in q], axis=0).tolist()}
            for f in range(4):
                d = [x["n3"][f"{ratio}|{f}"] for x in q]
                col = lambda k: [y[k] for y in d]  # noqa: E731
                t["n3"][FAMILIES[f]] = {"distinct": {k: float(np.mean(col(k))) for k in ("n_gate", "n_wear", "n_ungated")}, "wear_minus_gate": pct(col("wear"), col("gate"), boot),
                                        "ungated_minus_gate": pct(col("ungated_u"), col("gate_u"), boot)}
                m = lambda a: [x["n5"][a][ri] for x in q]  # noqa: E731
                t["n5"][FAMILIES[f]] = {c: pct(m(f"{c}|{-1 if c == 'ungated' else f}"), m(f"gate|{f}"), boot) for c in ("matched", "wear", "ungated")}
                d = [x["n6"][f"{ratio}|{f}"] for x in q]
                t["n6"][FAMILIES[f]] = {k: pct(col(k), get(f"gate|{f}", ri), boot) for k in ("cycle_same_setting", "episode_same_setting", "episode_selected")}
            o[str(ratio)] = t
        for h in ("40", "10"):
            v = [x["n4"][h] for x in q]
            each = np.sqrt([y["sq"] / y["n"] for y in v])
            o[f"n4_{h}"] = {"rmse": float(np.sqrt(sum(y["sq"] for y in v) / sum(y["n"] for y in v))), "mean_error": sum(y["sum"] for y in v) / sum(y["n"] for y in v),
                            "rmse_replicates": pct([1.0] * n, 1 - each / 100, boot)["mean"], "ci": np.percentile(each[boot].mean(1), [2.5, 97.5]).tolist(), "cycles": sum(y["n"] for y in v)}
        out[str(s)] = o
    (RUN / "results/stored.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    (RUN / "results").mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "run":
        rank = config_rank()
        jobs = [(s, r, rank) for s, n in ((0, 200), (1, 30), (2, 30)) for r in range(n)]
        if len(sys.argv) > 2:
            jobs = jobs[: int(sys.argv[2])]
        with ProcessPoolExecutor(4) as ex:
            rows = list(ex.map(replicate, jobs, chunksize=4))
        name = "stored_rows.json" if len(sys.argv) == 2 else "stored_rows_part.json"
        (RUN / "results" / name).write_text(json.dumps(rows) + "\n", encoding="utf-8", newline="\n")
        print("replicates", len(rows))
        if len(sys.argv) > 2:
            sys.exit(0)
    summary()
