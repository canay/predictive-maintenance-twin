"""Items E4, E5 and E6 of Amendment 1 to protocol V2: outcomes and sensitivity of the V2 policies under the renewal rule.

    python outcomes.py run        results/outcomes_rows.json
    python outcomes.py summary    results/outcomes.json
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[1]
os.environ["F08_RAW"], os.environ["F08_OUT"] = str(RUN / "raw"), str(RUN)
sys.path.insert(0, str(ROOT / "experiments/study1_rule_audit/src"))
import stored as S  # noqa: E402

RATIOS, H, K, P = S.RATIOS, S.H, S.K, S.P
FINE = np.arange(-1, 61)
CELLS = [(1.0, 0), (0.75, 0), (0.5, 0), (1.0, 2), (1.0, 5)]            # success probability, notice in cycles
CB, CF = (5, 10, 15, 20, 30), (10, 20, 30, 40)
ARMS = ["ungated"] + [f"{a}|{f}" for a in ("gate", "matched", "wear") for f in range(4)] + ["wear_limit", "wear_limit_by_type", "v1_ungated|-1", "v1_gate|1"]


def score(p, A, cell):
    """Expected cost rates (rows x ratios), early burden for ties, actions."""
    q, d = cell
    A = np.atleast_2d(A)
    act, lead = A >= 0, p.T - 1 - A
    if d:
        ok = act & (lead > d)
        cyc = np.where(ok, A + 1 + d, p.T).sum(1)
        cost = P * ok.sum(1)[:, None] + (~ok).sum(1)[:, None] * K
    else:
        cyc = (p.T - q * act * lead).sum(1)
        cost = P * act.sum(1)[:, None] + (p.E - q * act.sum(1))[:, None] * K
    late = (np.maximum(lead - 15, 0) * act).sum(1)
    return cost / cyc[:, None], late / cyc, act.sum(1)


def replicate(job):
    s, r, rank, ref = job
    z = np.load(S.RAW / f"scenario_{s}/rep_{r:03d}.npz")
    V, E = S.Pool(z, "val"), S.Pool(z, "ev")
    wear_end, rec, act_ev = E.aff.copy(), z["rec"], z["act_ev"].astype(int)
    fine = [np.vstack([p.first(p.near[p.rul <= h]) if h >= 0 else np.full(p.E, -1) for h in FINE]) for p in (V, E)]
    G = [p.gates(p.m).reshape(310, -1) for p in (V, E)]
    ug, hh, rk = np.searchsorted(FINE, H), np.tile(H, 31), np.repeat(rank, 10)
    W = []
    for f in range(4):
        q = np.arange(1, S.SIZE[f] + 1) / (S.SIZE[f] + 1)
        cuts = np.stack([np.quantile(V.w[V.r <= h], q) if np.any(V.r <= h) else np.full(S.SIZE[f], np.inf) for h in H], axis=1)
        W.append([np.stack([p.first(p.c[(p.r <= h) & (p.w >= cuts[j, i])]) for j in range(S.SIZE[f]) for i, h in enumerate(H)]) for p in (V, E)])
    out = {"s": s, "r": r, "share": float(wear_end.mean()), "wear": float(json.loads((S.RAW / f"scenario_{s}/rep_{r:03d}.json").read_text(encoding="utf-8"))["wear_mean_ev"]),
           "pass": [float(np.mean(z["pass_ev"][S.FAM == f])) for f in range(4)], "e4": {}, "e5": {}, "e6": {}}
    e = E.eid[E.near]
    err = E.rul - (E.T[e] - 1 - (E.near - E.start[e]))
    sel = wear_end[e] & (E.rul <= 40)
    out["life_error"] = [int(sel.sum()), float((err[sel] ** 2).sum())]

    # E4: action rows of the selected policies on the evaluation pool
    def limit(g):
        t = np.ceil(np.asarray(g) / E.inc).astype(int) - 1
        return np.where(t < E.T - 1, t, -1)

    def row(name, ri):
        arm, _, f = name.partition("|")
        h, q = ref["h"][name][ri], ref["p"][name][ri]
        if arm in ("ungated", "matched"):
            return fine[1][int(h) + 1]
        if arm == "gate":
            return G[1][int(q) * 10 + int(np.flatnonzero(H == h)[0])]
        if arm == "wear":
            return E.first(E.c[(E.r <= h) & (E.w >= q)])
        if arm == "wear_limit":
            return limit(np.full(E.E, h))
        if arm == "wear_limit_by_type":
            return limit(np.select([E.inc == q for q in (2, 3, 5)], ref["by_type"][ri]))
        i = np.flatnonzero((rec[:, 0] == 0) & (rec[:, 1] == RATIOS[ri]) & (rec[:, 2] == S.ARMS.index(arm[3:])) & (rec[:, 3] == int(f)))[0]
        return act_ev[i]

    for name in ARMS:
        for ri in range(3):
            A = row(name, ri)
            on, lead = A >= 0, E.T - 1 - A
            assert abs(score(E, A, CELLS[0])[0][0, ri] - ref["rate"][name][ri]) < 1e-12, (s, r, name, ri)
            w, o = on & wear_end, on & ~wear_end
            out["e4"][f"{RATIOS[ri]}|{name}"] = {
                "act": int(on.sum()), "act_wear": int(w.sum()), "act_other": int(o.sum()), "fail_wear": int((~on & wear_end).sum()), "fail_other": int((~on & ~wear_end).sum()),
                "cycles": int(np.where(on, A + 1, E.T).sum()), "all_cycles": int(E.T.sum()), "lead_wear": int(lead[w].sum()), "lead_other": int(lead[o].sum()),
                "B": [int(np.maximum(lead - c, 0)[on].sum()) for c in CB], "Bw": [int(np.maximum(lead - c, 0)[w].sum()) for c in CB],
                "F": [int((o | (on & (lead > c))).sum()) for c in CF], "Fw": [int((w & (lead > c)).sum()) for c in CF]}

    # E5: selection and score under every assumption; E6: equal numbers of different policies
    rng = np.random.default_rng(2722800000 + r + 1000 * s)
    for ci, cell in enumerate(CELLS):
        sf, sg = [score(p, a, cell) for p, a in ((V, fine[0]), (E, fine[1]))], [score(p, a, cell) for p, a in ((V, G[0]), (E, G[1]))]
        sw = [[score(V, w[0], cell), score(E, w[1], cell)] for w in W]
        for ri in range(3):
            u = ug[S.best(sf[0][0][ug, ri], sf[0][1][ug], H)]
            for f in range(4):
                c = np.flatnonzero(np.repeat(S.FAM == f, 10))
                b = c[S.best(sg[0][0][c, ri], sg[0][1][c], hh[c], rk[c])]
                m = S.best(np.abs(sf[0][2] - sg[0][2][b]), sf[0][0][:, ri], FINE)
                x = S.best(sw[f][0][0][:, ri], sw[f][0][1], np.tile(H, S.SIZE[f]), np.repeat(np.arange(S.SIZE[f]), 10))
                out["e5"][f"{ci}|{RATIOS[ri]}|{f}"] = [float(sg[1][0][b, ri]), float(sf[1][0][m, ri]), float(sw[f][1][0][x, ri]), float(sf[1][0][u, ri])]
                if ci == 0 and s == 0:
                    def ranked(rows, keys, ev):
                        order = np.lexsort(tuple(reversed(keys)))
                        _, first = np.unique(rows[order], axis=0, return_index=True)
                        return ev[order[np.sort(first)]]

                    def draw(cost, m_):
                        return float(cost[np.sort(np.stack([rng.choice(len(cost), m_, replace=False) for _ in range(200)]), axis=1)[:, 0]].mean())

                    g_ = ranked(G[0][c], (sg[0][0][c, ri], sg[0][1][c], hh[c], rk[c]), sg[1][0][c, ri])
                    w_ = ranked(W[f][0], (sw[f][0][0][:, ri], sw[f][0][1], np.tile(H, S.SIZE[f]), np.repeat(np.arange(S.SIZE[f]), 10)), sw[f][1][0][:, ri])
                    u_ = ranked(fine[0][ug], (sf[0][0][ug, ri], sf[0][1][ug], H), sf[1][0][ug, ri])
                    a, b_ = min(len(g_), len(w_)), min(len(g_), len(u_))
                    out["e6"][f"{RATIOS[ri]}|{f}"] = [len(g_), len(w_), len(u_), draw(g_, a), draw(w_, a), draw(g_, b_), draw(u_, b_)]
    return out


def pct(c, g, boot):
    c, g = np.asarray(c, float), np.asarray(g, float)
    return [float(100 * (c - g).mean() / c.mean()), *np.percentile(100 * (c - g)[boot].mean(1) / c[boot].mean(1), [2.5, 97.5]).tolist(), int((c > g).sum())]


def summary():
    rows, out = json.loads((RUN / "results/outcomes_rows.json").read_text(encoding="utf-8")), {}
    f3 = lambda x: f"{x[0]:+.2f} [{x[1]:+.2f},{x[2]:+.2f}]"  # noqa: E731
    for s in (0, 1, 2):
        q = [x for x in rows if x["s"] == s]
        boot = np.random.default_rng(2722000002).integers(0, len(q), (10000, len(q)))
        o = {"replicates": len(q), "share": float(np.mean([x["share"] for x in q])), "wear": float(np.mean([x["wear"] for x in q])),
             "pass": np.mean([x["pass"] for x in q], axis=0).tolist(), "life_error": float(np.sqrt(sum(x["life_error"][1] for x in q) / sum(x["life_error"][0] for x in q))), "e4": {}, "e5": {}, "e6": {}, "counts": {}}
        g = lambda a, k, j=None: np.array([x["e4"][a][k] if j is None else x["e4"][a][k][j] for x in q], float)  # noqa: E731, B023
        for a in q[0]["e4"]:
            t = {k: float(g(a, k).mean()) for k in ("act", "act_wear", "act_other", "fail_wear", "fail_other", "cycles", "lead_wear", "lead_other")}
            t["per_1000"] = {k: float((1000 * g(a, k) / g(a, "cycles")).mean()) for k in ("act", "act_wear", "act_other", "fail_wear", "fail_other")}
            t["B"], t["F"] = [float((1000 * g(a, "B", j) / g(a, "cycles")).mean()) for j in range(5)], [float((g(a, "F", j) / np.maximum(g(a, "act"), 1)).mean()) for j in range(4)]
            o["e4"][a] = t
        for kind, cuts in (("B", CB), ("Bw", CB), ("F", CF), ("Fw", CF)):
            for j, c in enumerate(cuts):
                for base in ("cycles", "all_cycles", "act"):
                    m = lambda a: float((g(a, kind, j) / np.maximum(g(a, base), 1)).mean())  # noqa: E731, B023
                    o["counts"][f"{kind}{c}|{base}"] = [sum(m(f"{r}|gate|{f}") > m(f"{r}|{x}|{f}") for r in RATIOS for f in range(4)) for x in ("matched", "wear")]
        for ci in range(len(CELLS)):
            for r in RATIOS:
                for f in range(4):
                    v = np.array([x["e5"][f"{ci}|{r}|{f}"] for x in q])
                    o["e5"][f"{ci}|{r}|{f}"] = {n: pct(v[:, i], v[:, 0], boot) for i, n in ((1, "matched"), (2, "wear"), (3, "ungated"))}
        if s == 0:
            for r in RATIOS:
                for f in range(4):
                    v = np.array([x["e6"][f"{r}|{f}"] for x in q])
                    o["e6"][f"{r}|{f}"] = {"n": v[:, :3].mean(0).tolist(), "wear": pct(v[:, 4], v[:, 3], boot), "ungated": pct(v[:, 6], v[:, 5], boot)}
        out[str(s)] = o
        print("== scenario", s, len(q), {k: (np.round(o[k], 4).tolist() if k != "replicates" else o[k]) for k in ("share", "wear", "pass", "life_error")})
        for a in ("10|ungated", "10|gate|0", "10|gate|1", "10|gate|2", "10|gate|3", "10|matched|1", "10|wear|1", "10|wear_limit", "10|v1_ungated|-1"):
            t = o["e4"][a]
            print(f"{a:18s}", {k: round(v, 1) for k, v in t.items() if isinstance(v, float)}, {k: round(v, 2) for k, v in t["per_1000"].items()}, "B", np.round(t["B"], 1).tolist(), "F", np.round(t["F"], 2).tolist())
        print("larger for the gate than for matched, wear:", {k: v for k, v in o["counts"].items() if k.endswith("|cycles") or k in ("B15|act", "B15|all_cycles", "F30|act")})
        for ci, cell in enumerate(CELLS):
            x = [o["e5"][f"{ci}|{r}|{f}"] for r in RATIOS for f in range(4)]
            both = [f"{r}|{f}" for r in RATIOS for f in range(4) if min(o["e5"][f"{ci}|{r}|{f}"][c][0] for c in ("matched", "wear")) > 0]
            print("assumption", cell, {n: (round(min(y[n][0] for y in x), 2), round(max(y[n][0] for y in x), 2)) for n in ("matched", "wear", "ungated")}, "above both", both,
                  "one positive", [(k, n, f3(o["e5"][f"{ci}|{k}"][n])) for k in [f"{r}|{f}" for r in RATIOS for f in range(4)] for n in ("matched", "wear") if o["e5"][f"{ci}|{k}"][n][0] > 0])
        if s == 0:
            print("equal numbers", {k: (np.round(v["n"], 0).tolist(), f3(v["wear"]), f3(v["ungated"])) for k, v in o["e6"].items()})
    (RUN / "results/outcomes.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        rank, ref = S.config_rank(), json.loads((RUN / "results/renewal_rows.json").read_text(encoding="utf-8"))
        jobs = [(x["s"], x["r"], rank, x) for x in ref][:: int(sys.argv[2]) if len(sys.argv) > 2 else 1]
        with ProcessPoolExecutor(4) as ex:
            rows = list(ex.map(replicate, jobs, chunksize=4))
        name = "outcomes_rows.json" if len(sys.argv) == 2 else "outcomes_part.json"
        (RUN / "results" / name).write_text(json.dumps(rows) + "\n", encoding="utf-8", newline="\n")
        print("replicates", len(rows))
        if len(sys.argv) > 2:
            sys.exit(0)
    summary()
