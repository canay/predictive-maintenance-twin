"""Second computation of N1, N2, N3, N5 and N6. Imports nothing from stored.py; whole numbers and episode loops instead of matrices.

    python recompute2.py [LIMIT]     compares with results/stored_rows.json, results/recompute2.json

Costs are kept in twentieths (22 per action, 20 ratio + 10 per failure), so that two cost rates are compared without rounding.
For N3 the mean over all subsets is computed exactly from the ranks; the first program averages 200 random subsets.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from numba import njit

RUN = Path(__file__).resolve().parents[1]
RAW = RUN.parents[1] / "experiments/study1_first_replicates/raw"
GRID = [2, 3, 5, 8, 12, 16, 20, 24, 32, 40]
FIRST_OF_FAMILY, SIZE = [0, 1, 7, 16], [1, 6, 9, 15]
ARM = {"ungated": 0, "fine": 1, "gate": 2, "matched": 3, "wear": 4, "permuted": 5}


@njit(cache=True)
def account(first, life, mode, w):
    """Weighted actions, failures, cycles and late cycles of one policy."""
    a = f = c = late = 0.0
    for e in range(len(life)):
        if first[e] >= 0:
            a += w[e]
            late += w[e] * max(life[e] - 1 - first[e] - 15, 0)
            if mode[e] <= 1:
                c += w[e] * (first[e] + 1)
                continue
        f += w[e]
        c += w[e] * life[e]
    return a, f, c, late


@njit(cache=True)
def first_hits(ep, cyc, ok, n):
    out = np.full(n, -1)
    for i in range(len(ep)):
        if ok[i] and out[ep[i]] < 0:
            out[ep[i]] = cyc[i]
    return out


@njit(cache=True)
def last_hits(ep, cyc, ok, n):
    out = np.full(n, -1)
    for i in range(len(ep)):
        if ok[i]:
            out[ep[i]] = cyc[i]
    return out


class P:
    def __init__(self, z, tag):
        self.life, self.mode, self.n = z["T_" + tag].astype(np.int64), z["mode_" + tag].astype(np.int64), len(z["T_" + tag])
        self.step = z["inc_" + tag].astype(np.int64)
        ends = np.cumsum(self.life)
        where = lambda i: (np.searchsorted(ends, i, side="right"), i - (ends - self.life)[np.searchsorted(ends, i, side="right")])  # noqa: E731
        near, cand = z[tag + "_near"].astype(np.int64), z[tag + "_cand"].astype(np.int64)
        self.e, self.t = where(near)
        self.p = z[tag + "_near_rul"]
        at = {int(v): i for i, v in enumerate(near)}
        pick = np.array([at[int(v)] for v in cand], dtype=np.int64)
        self.ce, self.ct, self.cp = self.e[pick], self.t[pick], self.p[pick]
        self.cw = (self.ct + 1) * self.step[self.ce]                   # wear from the cycle number, not from the stored value
        assert np.array_equal(self.cw, z[tag + "_near_wear"][pick].astype(np.int64))
        bits = z[tag + "_masks"]
        self.g = np.array([(bits[i // 8] >> (7 - i % 8)) & 1 for i in range(31)]).astype(bool)
        self.o = z[tag + "_perm_order"].astype(np.int64)
        self.one = np.ones(self.n)

    def acc(self, first, w=None):
        return account(first, self.life, self.mode, self.one if w is None else w)


def rate(v, ratio):
    return (22 * v[0] + (20 * ratio + 10) * v[1]) / (20 * v[2])


def better(u, v, ratio, ku, kv):
    """True if policy u comes before policy v: lower cost rate, lower burden, then the tie keys."""
    a, b = (22 * round(u[0]) + (20 * ratio + 10) * round(u[1])) * round(v[2]), (22 * round(v[0]) + (20 * ratio + 10) * round(v[1])) * round(u[2])
    if a != b:
        return a < b
    a, b = round(u[3]) * round(v[2]), round(v[3]) * round(u[2])
    return a < b if a != b else ku < kv


def choose(items, ratio):
    """items: [(accounts, tie key)]; index of the best."""
    k = 0
    for i in range(1, len(items)):
        if better(items[i][0], items[k][0], ratio, items[i][1], items[k][1]):
            k = i
    return k


def ranked(items, ratio):
    from functools import cmp_to_key
    return sorted(range(len(items)), key=cmp_to_key(lambda i, j: -1 if better(items[i][0], items[j][0], ratio, items[i][1], items[j][1]) else 1))


def expected_best(costs, m):
    """Mean cost of the best of m candidates drawn without replacement, costs in the order of selection."""
    n = len(costs)
    return sum(c * math.comb(n - 1 - i, m - 1) for i, c in enumerate(costs[: n - m + 1])) / math.comb(n, m)


def distinct(rows, order):
    seen, keep = set(), []
    for i in order:
        k = rows[i].tobytes()
        if k not in seen:
            seen.add(k)
            keep.append(i)
    return keep


def names_rank():
    sys.path.insert(0, str(RAW.parents[1] / "study1_original/src"))
    import run_e5
    ids = [c["id"] for c in run_e5.CONFIGS]
    return [sorted(ids).index(i) for i in ids]


def one(s, r, rank, want):
    z = np.load(RAW / f"scenario_{s}/rep_{r:03d}.npz")
    V, E, rec, act = P(z, "val"), P(z, "ev"), z["rec"], z["act_ev"].astype(np.int64)
    gap, exact = [], []

    def same(a, b):
        gap.append(abs(a - b) / abs(b))

    row = {(int(x[1]), int(x[2]), int(x[3])): i for i, x in enumerate(rec) if x[0] == 0 and x[2] < 6}
    plain = [[first_hits(p.e, p.t, p.p <= h, p.n) for h in GRID] for p in (V, E)]
    dead = [np.where(p.mode <= 1, 1, 0) for p in (V, E)]
    know = [[np.where(d == 1, f, -1) for f in a] for d, a in zip(dead, plain)]
    late = [[np.where(d == 1, last_hits(p.e, p.t, p.p <= h, p.n), -1) for h in GRID] for d, p in zip(dead, (V, E))]
    best_time = np.where((dead[1] == 1) & (plain[1][-1] >= 0), E.life - 2, -1)
    limits = {}
    for name, grid in (("wear_limit", list(range(100, 241, 5)) + [None]), ("age_limit", list(range(5, 121)) + [None])):
        limits[name] = (grid, [[np.array([-1 if g is None else next((t for t in ((g + p.step[e] - 1) // p.step[e] - 1 if name == "wear_limit" else g - 1,) if t < p.life[e] - 1), -1) for e in range(p.n)]) for g in grid] for p in (V, E)])
    gate = [np.array([[first_hits(p.ce, p.ct, p.g[i] & (p.cp <= h), p.n) for h in GRID] for i in range(31)]).reshape(310, -1) for p in (V, E)]
    ga = [[p.acc(x) for x in g] for p, g in zip((V, E), gate)]
    keys = [(GRID[i % 10], rank[i // 10]) for i in range(310)]
    pa = [[p.acc(x) for x in a] for p, a in zip((V, E), plain)]

    # donors of the episode-wise shuffle, with the generator calls of the first program
    rng, take = np.random.default_rng(2712900000 + r + 1000 * s), []
    for p in (V, E):
        have = sorted(set(p.ce.tolist()))
        lines = {e: np.flatnonzero(p.ce == e) for e in have}
        new = np.arange(len(p.ce))
        for step in (2, 3, 5):
            q = [e for e in have if p.step[e] == step]
            if len(q) < 2:
                continue
            q = [q[i] for i in rng.permutation(len(q))]
            for i, e in enumerate(q):
                donor = lines[q[i - 1]]
                for k, at in enumerate(lines[e]):
                    new[at] = donor[min(k, len(donor) - 1)]
        take.append(new)
    shuffled = [np.array([[first_hits(p.ce, p.ct, p.g[i][t] & (p.cp <= h), p.n) for h in GRID] for i in range(31)]).reshape(310, -1) for p, t in zip((V, E), take)]
    sa = [[p.acc(x) for x in g] for p, g in zip((V, E), shuffled)]
    share = np.array([(E.mode == k).sum() for k in range(5)]) / E.n
    weight = np.array([46, 98, 115, 95, 19]) / 373 / share
    w = weight[E.mode]

    for ri, ratio in enumerate((5, 10, 20)):
        def stored(arm, f=-1):
            return act[row[ratio, ARM[arm], f]]
        for arm, fs in (("ungated", [-1]), ("fine", [-1]), ("gate", range(4)), ("matched", range(4)), ("wear", range(4))):
            for f in fs:
                same(want["rate"][f"{arm}|{f}"][ri], rate(E.acc(stored(arm, f)), ratio))
                same(want["n5"][f"{arm}|{f}"][ri], rate(E.acc(stored(arm, f), w), ratio))
        for name, a in (("veto", know), ("latest", late)):
            k = choose([(V.acc(x), (h,)) for x, h in zip(a[0], GRID)], ratio)
            same(want["n1"][name][ri], rate(E.acc(a[1][k]), ratio))
        same(want["n1"]["perfect"][ri], rate(E.acc(best_time), ratio))
        for name, (grid, a) in limits.items():
            acc = [(V.acc(x)[:3] + (0,), (-(g or 10 ** 6),)) for x, g in zip(a[0], grid)]
            k = choose(acc, ratio)
            same(want["n2"][name]["rate"][ri], rate(E.acc(a[1][k]), ratio))
            exact.append((grid[k] or 10 ** 6) == want["n2"][name]["limit"][ri])
        # limits per machine type: the stored limits give the stored cost and no single change lowers the validation cost
        grid, a = limits["wear_limit"]
        three = [grid.index(None if x == 10 ** 6 else x) for x in want["n2"]["wear_limit_by_type"]["limit"][ri]]

        def mixed(p, side, j):
            return p.acc(np.select([p.step == q for q in (2, 3, 5)], [a[side][k] for k in j]))
        same(want["n2"]["wear_limit_by_type"]["rate"][ri], rate(mixed(E, 1, three), ratio))
        here = rate(mixed(V, 0, three), ratio)
        exact.append(all(rate(mixed(V, 0, three[:q] + [k] + three[q + 1:]), ratio) >= here - 1e-12 for q in range(3) for k in range(len(grid))))
        for f in range(4):
            sel = list(range(10 * FIRST_OF_FAMILY[f], 10 * (FIRST_OF_FAMILY[f] + SIZE[f])))
            c = [(sa[0][i], keys[i]) for i in sel]
            i = sel[choose(c, ratio)]
            t = want["n6"][f"{ratio}|{f}"]
            same(t["episode_selected"], rate(sa[1][i], ratio))
            st = rec[row[ratio, 2, f]]
            at = int(st[4]) * 10 + GRID.index(int(st[5]))
            same(t["episode_same_setting"], rate(sa[1][at], ratio))
            same(t["cycle_same_setting"], rate(E.acc(first_hits(E.ce, E.ct, E.g[at // 10][E.o] & (E.cp <= GRID[at % 10]), E.n)), ratio))
            # N3 with exact means
            q = (np.arange(1, SIZE[f] + 1)) / (SIZE[f] + 1)
            cut = [np.quantile(V.cw[V.cp <= h].astype(float), q) if (V.cp <= h).any() else np.full(SIZE[f], np.inf) for h in GRID]
            wear = [np.array([first_hits(p.ce, p.ct, (p.cp <= h) & (p.cw >= cut[hi][j]), p.n) for j in range(SIZE[f]) for hi, h in enumerate(GRID)]) for p in (V, E)]
            wk = [(h, j) for j in range(SIZE[f]) for h in GRID]
            gi = [sel[i] for i in ranked([(ga[0][i], keys[i]) for i in sel], ratio)]
            gi = distinct(gate[0], gi)
            wi = distinct(wear[0], ranked([(V.acc(x), k) for x, k in zip(wear[0], wk)], ratio))
            ui = distinct(np.array(plain[0]), ranked([(x, (h,)) for x, h in zip(pa[0], GRID)], ratio))
            m, mu, t = min(len(gi), len(wi)), min(len(gi), len(ui)), want["n3"][f"{ratio}|{f}"]
            exact.append((len(gi), len(wi), len(ui)) == (t["n_gate"], t["n_wear"], t["n_ungated"]))
            e = {"gate": expected_best([rate(ga[1][i], ratio) for i in gi], m), "wear": expected_best([rate(E.acc(wear[1][i]), ratio) for i in wi], m),
                 "gate_u": expected_best([rate(ga[1][i], ratio) for i in gi], mu), "ungated_u": expected_best([rate(pa[1][i], ratio) for i in ui], mu)}
            draws.append([s, ratio, f, 100 * (t["wear"] - t["gate"]) / t["wear"], 100 * (e["wear"] - e["gate"]) / e["wear"], 100 * (t["ungated_u"] - t["gate_u"]) / t["ungated_u"], 100 * (e["ungated_u"] - e["gate_u"]) / e["ungated_u"]])
    return max(gap), len(gap), sum(1 for x in exact if not x), len(exact)


draws = []
if __name__ == "__main__":
    W = {(x["s"], x["r"]): x for x in json.loads((RUN / "results/stored_rows.json").read_text(encoding="utf-8"))}
    todo = sorted(W)[: int(sys.argv[1])] if len(sys.argv) > 1 else sorted(W)
    rank, worst, n, bad, m = names_rank(), 0.0, 0, 0, 0
    for i, (s, r) in enumerate(todo):
        a, b, c, d = one(s, r, rank, W[s, r])
        worst, n, bad, m = max(worst, a), n + b, bad + c, m + d
        if (i + 1) % 20 == 0:
            print(i + 1, worst, bad, flush=True)
    D = np.array(draws)
    cells = {}
    for s, ratio, f in sorted({tuple(x[:3]) for x in draws}):
        q = D[(D[:, 0] == s) & (D[:, 1] == ratio) & (D[:, 2] == f)]
        cells[f"{int(s)}|{int(ratio)}|{int(f)}"] = [float(v) for v in q[:, 3:].mean(axis=0)]
    far = max(max(abs(v[0] - v[1]), abs(v[2] - v[3])) for v in cells.values())
    out = {"replicates": len(todo), "cost_rates_compared": n, "largest_relative_difference": worst, "settings_and_counts_compared": m, "different": bad, "n3_exact_against_drawn_percent": cells, "n3_largest_gap_of_means_points": far}
    print({k: v for k, v in out.items() if k != "n3_exact_against_drawn_percent"})
    if len(sys.argv) == 1:
        (RUN / "results/recompute2.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
