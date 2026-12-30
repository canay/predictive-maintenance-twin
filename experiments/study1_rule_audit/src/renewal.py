"""All policies of the stored replicates selected and scored with the renewal rule (every replacement ends the life of a tool).

    python renewal.py [N]      results/renewal_rows.json and results/renewal.json

The renewal rule charges p and a + 1 cycles for a tool that is replaced, and k and T cycles for one that fails. `mode-aware` is the
rule that keeps a replaced tool in the account until a later shock (called corrected rule in protocol V1).
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import stored as S

RATIOS, H = S.RATIOS, S.H
FINE = np.arange(-1, 61)


def shuffle_rows(p, order):
    m = p.m[:, order]
    return p.gates(m)


def replicate(job):
    s, r, rank = job
    z = np.load(S.RAW / f"scenario_{s}/rep_{r:03d}.npz")
    V, E, rec, act = S.Pool(z, "val"), S.Pool(z, "ev"), z["rec"], z["act_ev"].astype(int)
    knows = [p.aff.copy() for p in (V, E)]
    for p in (V, E):
        p.aff = np.ones(p.E, dtype=bool)
    hh, rk = np.tile(H, 31), np.repeat(rank, 10)
    out = {"s": s, "r": r, "rate": {}, "aware": {}, "h": {}, "n": {}, "p": {}}

    def put(name, ri, row, h=None, extra=None):
        out["p"].setdefault(name, [None] * 3)[ri] = extra
        out["rate"].setdefault(name, [None] * 3)[ri] = float(E.score(row)[0][0, ri])
        out["n"].setdefault(name, [None] * 3)[ri] = int((row >= 0).sum())
        out["h"].setdefault(name, [None] * 3)[ri] = None if h is None else int(h)
        E.aff = knows[1]
        out["aware"].setdefault(name, [None] * 3)[ri] = float(E.score(row)[0][0, ri])
        E.aff = np.ones(E.E, dtype=bool)

    fine = [np.vstack([p.first(p.near[p.rul <= h]) if h >= 0 else np.full(p.E, -1) for h in FINE]) for p in (V, E)]
    ug = np.searchsorted(FINE, H)
    sf = V.score(fine[0])
    G = [p.gates(p.m).reshape(310, -1) for p in (V, E)]
    Q = [shuffle_rows(p, p.order).reshape(310, -1) for p in (V, E)]
    rng = np.random.default_rng(2712900000 + r + 1000 * s)
    X = [p.gates(p.m[:, S.episode_shuffle(p, rng)]).reshape(310, -1) for p in (V, E)]
    sg, sq, sx = V.score(G[0]), V.score(Q[0]), V.score(X[0])
    for ri in range(3):
        k = ug[S.best(sf[0][ug, ri], sf[1][ug], H)]
        put("ungated", ri, fine[1][k], FINE[k])
        k = S.best(sf[0][:, ri], sf[1], FINE)
        put("fine", ri, fine[1][k], FINE[k])
        for f in range(4):
            sel = np.flatnonzero(np.repeat(S.FAM == f, 10))
            for name, sc, rows in (("gate", sg, G[1]), ("shuffled", sq, Q[1]), ("episode_shuffled", sx, X[1])):
                b = sel[S.best(sc[0][sel, ri], sc[1][sel], hh[sel], rk[sel])]
                put(f"{name}|{f}", ri, rows[b], hh[b], int(b) // 10)
                if name == "gate":
                    k = S.best(np.abs(sf[2] - sg[2][b]), sf[0][:, ri], FINE)
                    put(f"matched|{f}", ri, fine[1][k], FINE[k])
                    put(f"shuffled_same|{f}", ri, Q[1][b], hh[b])
    for f in range(4):
        q = np.arange(1, S.SIZE[f] + 1) / (S.SIZE[f] + 1)
        cuts = np.stack([np.quantile(V.w[V.r <= h], q) if np.any(V.r <= h) else np.full(S.SIZE[f], np.inf) for h in H], axis=1)
        W = [np.stack([p.first(p.c[(p.r <= h) & (p.w >= cuts[j, hi])]) for j in range(S.SIZE[f]) for hi, h in enumerate(H)]) for p in (V, E)]
        sw = V.score(W[0])
        for ri in range(3):
            b = S.best(sw[0][:, ri], sw[1], np.tile(H, S.SIZE[f]), np.repeat(np.arange(S.SIZE[f]), 10))
            put(f"wear|{f}", ri, W[1][b], H[b % 10], float(cuts[b // 10, b % 10]))

    def limits(p, grid, wear):
        t = np.stack([(np.ceil(g / p.inc).astype(int) if wear else np.full(p.E, g)) - 1 for g in grid])
        return np.where(t < p.T - 1, t, -1)

    for name, grid, wear in (("wear_limit", S.WEAR_LIMITS, True), ("age_limit", S.AGE_LIMITS, False)):
        a, b = limits(V, grid, wear), limits(E, grid, wear)
        sa = V.score(a)[0]
        for ri in range(3):
            i = S.best(sa[:, ri], -grid)
            put(name, ri, b[i], grid[i])
    LV, LE, n = limits(V, S.WEAR_LIMITS, True), limits(E, S.WEAR_LIMITS, True), len(S.WEAR_LIMITS)
    part = np.stack([[((LV >= 0) * (V.inc == q)).sum(1), ((LV < 0) * (V.inc == q)).sum(1), (np.where(LV >= 0, LV + 1, V.T) * (V.inc == q)).sum(1)] for q in (2, 3, 5)])
    out["by_type"] = []
    for ri in range(3):
        def total(j):
            t = sum(part[q][:, j[q]] for q in range(3))
            return float((S.P * t[0] + S.K[ri] * t[1]) / t[2])
        i0 = S.best([total((j, j, j)) for j in range(n)], -S.WEAR_LIMITS)
        j, val, moved = [i0] * 3, total((i0,) * 3), True
        while moved:
            moved = False
            for q in range(3):
                c = [total(tuple(x if u == q else j[u] for u in range(3))) for x in range(n)]
                b = S.best(c, -S.WEAR_LIMITS)
                if c[b] < val - 1e-15:
                    j[q], val, moved = b, c[b], True
        row = np.select([E.inc == q for q in (2, 3, 5)], [LE[x] for x in j])
        put("wear_limit_by_type", ri, row)
        out["by_type"].append([int(S.WEAR_LIMITS[x]) for x in j])

    # policies with knowledge: the coming failure is by wear (veto); one cycle before every wear failure
    U = [np.stack([p.first(p.near[p.rul <= h]) for h in H]) for p in (V, E)]
    veto = [np.where(a, u, -1) for a, u in zip(knows, U)]
    sv = V.score(veto[0])
    for ri in range(3):
        put("veto", ri, veto[1][S.best(sv[0][:, ri], sv[1], H)])
        put("perfect", ri, np.where(knows[1] & (U[1][-1] >= 0), E.T - 2, -1))
    # policies that protocol V1 selected with the mode-aware rule
    base = rec[:, 0] == 0
    for arm, fams in (("ungated", [-1]), ("gate", range(4)), ("matched", range(4)), ("wear", range(4))):
        for f in fams:
            for ri in range(3):
                i = np.flatnonzero(base & (rec[:, 1] == RATIOS[ri]) & (rec[:, 2] == S.ARMS.index(arm)) & (rec[:, 3] == f))[0]
                put(f"v1_{arm}|{f}", ri, act[i], rec[i, 5])
    return out


def pct(c, g, boot):
    v = 100 * (np.asarray(c) - np.asarray(g)) / np.asarray(c)
    return {"mean": float(v.mean()), "ci": np.percentile(v[boot].mean(1), [2.5, 97.5]).tolist(), "better": int((v > 0).sum())}


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    rank = S.config_rank()
    jobs = [(s, r, rank) for s, n in zip((0, 1, 2), (int(x) for x in os.environ.get("F08_PLAN", "200,30,30").split(","))) for r in range(n)][:limit]
    with ProcessPoolExecutor(3) as ex:
        rows = list(ex.map(replicate, jobs, chunksize=4))
    out = {}
    f = lambda x: f"{x['mean']:+.2f} [{x['ci'][0]:+.2f},{x['ci'][1]:+.2f}] {x['better']}"  # noqa: E731
    for s in sorted({x["s"] for x in rows}):
        q = [x for x in rows if x["s"] == s]
        boot = np.random.default_rng(271001).integers(0, len(q), (10000, len(q)))
        g = lambda a, ri, k="rate": [x[k][a][ri] for x in q]  # noqa: E731, B023
        o = {"replicates": len(q)}
        for ri, ratio in enumerate(RATIOS):
            t = {}
            for i, fam in enumerate(S.FAMILIES):
                t[fam] = {c: pct(g(f"{c}|{i}" if c not in ("ungated", "fine", "wear_limit", "wear_limit_by_type", "age_limit") else c, ri), g(f"gate|{i}", ri), boot)
                          for c in ("matched", "wear", "shuffled", "shuffled_same", "episode_shuffled", "ungated", "fine", "wear_limit", "wear_limit_by_type", "age_limit")}
            t["against_ungated"] = {a: pct(g("ungated", ri), g(a, ri), boot) for a in ("fine", "wear|1", "wear_limit", "wear_limit_by_type", "age_limit", "veto", "perfect", "v1_ungated|-1")}
            t["settings"] = {a: [float(np.mean(g(a, ri, "h"))), float(np.mean(g(a, ri, "n")))] for a in ("ungated", "fine", "gate|0", "gate|1", "gate|2", "gate|3", "matched|0", "matched|1", "matched|2", "matched|3", "wear|0", "wear|1", "wear|2", "wear|3", "wear_limit", "age_limit", "v1_ungated|-1", "v1_gate|1")}
            t["by_type"] = np.median([x["by_type"][ri] for x in q], axis=0).tolist()
            o[str(ratio)] = t
        out[str(s)] = o
        print("== scenario", s, len(q))
        for ratio in RATIOS:
            t = o[str(ratio)]
            for fam in S.FAMILIES:
                print(ratio, f"{fam:12s}", {k: f(v) for k, v in t[fam].items() if k in ("matched", "wear", "ungated", "shuffled", "episode_shuffled", "wear_limit_by_type")})
            print(ratio, "against ungated", {k: f(v) for k, v in t["against_ungated"].items()})
            print(ratio, "h, actions", {k: [round(x, 1) for x in v] for k, v in t["settings"].items()}, "types", t["by_type"])
    if limit is None:
        (S.OUT / "results").mkdir(parents=True, exist_ok=True)
        for name, obj in (("renewal_rows.json", rows), ("renewal.json", out)):
            (S.OUT / "results" / name).write_text(json.dumps(obj, indent=1 if name == "renewal.json" else None) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
