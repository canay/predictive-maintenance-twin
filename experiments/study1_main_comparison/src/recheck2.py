"""Second computation of the sensitivity results: limits, shuffled gates, events, and the five assumptions, from episodes and exact fractions.

    python recheck2.py STEP        every STEP-th replicate, results/recheck2.json
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction

import numpy as np

import confirm as C

H, SIZE, RUN = C.H, C.SIZE, C.RUN
FAM = [f for f, n in enumerate(SIZE) for _ in range(n)]
ASSUME = [(Fraction(1), 0), (Fraction(3, 4), 0), (Fraction(1, 2), 0), (Fraction(1), 2), (Fraction(1), 5)]


def cost(rows, ratio, q=Fraction(1), wait=0):
    """rows: (life, action cycle or None); twenty times the cost over twenty times the cycles."""
    k, c, d = C.K20[ratio], Fraction(0), Fraction(0)
    for T, t in rows:
        if t is None:
            c, d = c + k, d + T
        elif wait:
            ok = t + wait < T - 1
            c, d = c + (22 if ok else k), d + (t + 1 + wait if ok else T)
        else:
            c, d = c + 22 + (1 - q) * k, d + q * (t + 1) + (1 - q) * T
    return c / (20 * d)


def early(rows):
    return sum(max(0, T - 1 - t - 15) for T, t in rows if t is not None)


def one(job):
    x, ids, out5, out4 = job
    s, r = x["s"], x["r"]
    z = np.load(RUN / f"raw/scenario_{s}/rep_{r:03d}.npz")
    pools = {"val": C.episodes(z, "val"), "ev": C.episodes(z, "ev")}
    rank = {i: n for n, i in enumerate(sorted(range(31), key=lambda i: ids[i]))}
    act = lambda tag, rule: [(e["T"], rule(e)) for e in pools[tag]]  # noqa: E731
    fine = {tag: {h: act(tag, C.first_near(h)) if h >= 0 else [(e["T"], None) for e in pools[tag]] for h in range(-1, 61)} for tag in pools}
    gate = {tag: {(i, h): act(tag, C.first_gate(i, h)) for i in range(31) for h in H} for tag in pools}
    cand = [(q[1], q[2]) for e in pools["val"] for q in e["cand"]]
    cr, cw = np.array([q[0] for q in cand]), np.array([q[1] for q in cand])
    wear = []
    for f in range(4):
        cuts = {(j, h): float(np.quantile(cw[cr <= h], (j + 1) / (SIZE[f] + 1))) if (cr <= h).any() else float("inf") for h in H for j in range(SIZE[f])}
        wear.append({tag: {k: act(tag, C.first_wear(c, k[1])) for k, c in cuts.items()} for tag in pools})
    n, bad = 0, []

    def same(name, a, b):
        nonlocal n
        n += 1
        if abs(float(a) - float(b)) > 1e-12:
            bad.append([s, r, name, float(a), float(b)])

    # limits on wear and age
    for tag, inc in (("val", z["inc_val"]), ("ev", z["inc_ev"])):
        pools[tag + "_inc"] = [int(v) for v in inc]

    def limit(tag, g, age=False):
        rows = []
        for e, inc in zip(pools[tag], pools[tag + "_inc"]):
            m = g if age else -(-g // inc)
            rows.append((e["T"], m - 1 if m - 1 < e["T"] - 1 else None))
        return rows
    for name, grid, age in (("wear_limit", [*range(100, 241, 5), 10 ** 6], False), ("age_limit", [*range(5, 121), 10 ** 6], True)):
        table = {g: limit("val", g, age) for g in grid}
        for ri, ratio in enumerate((5, 10, 20)):
            g = min(grid, key=lambda v: (cost(table[v], ratio), -v))
            same(name, cost(limit("ev", g, age), ratio), x["rate"][name][ri])
    for ri, ratio in enumerate((5, 10, 20)):
        lim = {2: x["by_type"][ri][0], 3: x["by_type"][ri][1], 5: x["by_type"][ri][2]}
        rows = [(e["T"], (-(-lim[i] // i) - 1) if (-(-lim[i] // i) - 1) < e["T"] - 1 else None) for e, i in zip(pools["ev"], pools["ev_inc"])]
        same("by_type", cost(rows, ratio), x["rate"]["wear_limit_by_type"][ri])
    # the five assumptions, everything selected again
    for ci, (q, wait) in enumerate(ASSUME):
        for ratio in (5, 10, 20):
            fc = {h: cost(v, ratio, q, wait) for h, v in fine["val"].items()}
            u = min(H, key=lambda h: (fc[h], Fraction(early(fine["val"][h]), 1) / sum_cycles(fine["val"][h], q, wait), h))
            for f in range(4):
                keys = [k for k in gate["val"] if FAM[k[0]] == f]
                g = min(keys, key=lambda k: (cost(gate["val"][k], ratio, q, wait), Fraction(early(gate["val"][k]), 1) / sum_cycles(gate["val"][k], q, wait), k[1], rank[k[0]]))
                na = sum(t is not None for _, t in gate["val"][g])
                m = min(fine["val"], key=lambda h: (abs(sum(t is not None for _, t in fine["val"][h]) - na), fc[h], h))
                w = min(wear[f]["val"], key=lambda k: (cost(wear[f]["val"][k], ratio, q, wait), Fraction(early(wear[f]["val"][k]), 1) / sum_cycles(wear[f]["val"][k], q, wait), k[1], k[0]))
                want = out5[f"{ci}|{ratio}|{f}"]
                for name, rows, v in (("gate", gate["ev"][g], want[0]), ("matched", fine["ev"][m], want[1]), ("wear", wear[f]["ev"][w], want[2]), ("ungated", fine["ev"][u], want[3])):
                    same(f"{ci}|{ratio}|{name}|{f}", cost(rows, ratio, q, wait), v)
    # events of the ungated policy and one gate
    mode = z["mode_ev"].tolist()
    for ri, ratio in enumerate((5, 10, 20)):
        for name, rows in (("ungated", fine["ev"][x["h"]["ungated"][ri]]), ("gate|1", gate["ev"][x["p"]["gate|1"][ri], x["h"]["gate|1"][ri]])):
            e = out4[f"{ratio}|{name}"]
            got = {"act_wear": sum(t is not None and m < 2 for (_, t), m in zip(rows, mode)), "act_other": sum(t is not None and m > 1 for (_, t), m in zip(rows, mode)),
                   "fail_wear": sum(t is None and m < 2 for (_, t), m in zip(rows, mode)), "fail_other": sum(t is None and m > 1 for (_, t), m in zip(rows, mode)),
                   "cycles": sum(T if t is None else t + 1 for T, t in rows)}
            for k, v in got.items():
                same(f"events {name} {k}", v, e[k])
            same(f"events {name} B15", early(rows), e["B"][2])
    return n, bad


def sum_cycles(rows, q, wait):
    """Divisor of the early burden in the tie rule of outcomes.py."""
    if wait:
        return sum(T if t is None or t + wait >= T - 1 else t + 1 + wait for T, t in rows)
    return sum(Fraction(T) if t is None else q * (t + 1) + (1 - q) * T for T, t in rows)


def main():
    rows = json.loads((RUN / "results/renewal_rows.json").read_text(encoding="utf-8"))
    out = {(x["s"], x["r"]): x for x in json.loads((RUN / "results/outcomes_rows.json").read_text(encoding="utf-8"))}
    ids = C.names()
    jobs = [(x, ids, out[x["s"], x["r"]]["e5"], out[x["s"], x["r"]]["e4"]) for x in rows][:: int(sys.argv[1])]
    with ProcessPoolExecutor(2) as ex:
        res = list(ex.map(one, jobs))
    bad = [b for _, q in res for b in q]
    text = json.dumps({"replicates": len(jobs), "values": sum(n for n, _ in res), "differences": len(bad), "examples": bad[:12]}, indent=1)
    (RUN / "results/recheck2.json").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
