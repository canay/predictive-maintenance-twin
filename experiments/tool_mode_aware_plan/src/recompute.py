"""Second computation of the reported numbers. Imports neither the runner, nor the r0 evaluator, nor analyze.py.

1. First actions of the selected policies are rebuilt from the stored cycles, RUL predictions and gate masks.
2. All validation selections of the baseline cell are repeated with exact fractions.
3. Costs of the evaluation pools are summed episode by episode, and the reported contrasts are compared with results/*.json.
4. The sign-flip p-values and the bootstrap intervals are repeated with other random numbers.

    python recompute.py [FOLDER] [--reps N]
"""
import argparse
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("folder", nargs="?", default=str(Path(__file__).resolve().parents[1]))
ap.add_argument("--reps", type=int, default=0, help="replicates per scenario for steps 1 and 2 (0 = all)")
arg = ap.parse_args()
RUN = Path(arg.folder)
M = json.loads((RUN / "manifest.json").read_text(encoding="utf-8"))
ARM = {a: i for i, a in enumerate(M["arms"])}
FAM_OF, IDS, HS = np.array(M["config_family"]), M["config_ids"], M["h_select"]
RANK = {i: k for k, i in enumerate(sorted(range(len(IDS)), key=lambda i: IDS[i]))}
WEAR_RELATED = {M["modes"].index("TWF"), M["modes"].index("OSF")}
bad = {"first_actions": 0, "selections": 0, "contrasts": 0, "p_values": 0, "intervals": 0}
done = {k: 0 for k in bad}


def actions(z, tag, idx):
    """First cycle of every episode among the global cycle numbers idx; -1 without any."""
    T = z[f"T_{tag}"].astype(np.int64)
    end = np.cumsum(T)
    ep = np.searchsorted(end, idx, side="right")
    first = {}
    for e, i in zip(ep.tolist(), idx.tolist()):
        first.setdefault(e, i)
    return np.array([first[e] - (end[e] - T[e]) if e in first else -1 for e in range(len(T))])


def cycles(z, tag, arm, cfg, h, cut):
    near, rul = z[f"{tag}_near"].astype(np.int64), z[f"{tag}_near_rul"]
    if arm in (ARM["ungated"], ARM["fine"], ARM["matched"], ARM["ungated_origsel"], ARM["ungated_corrsel"]):
        return near[rul <= h]
    cand = z[f"{tag}_cand"].astype(np.int64)
    where = np.searchsorted(near, cand)
    assert (near[where] == cand).all()
    on = rul[where] <= h
    if arm == ARM["wear"]:
        return cand[on & (z[f"{tag}_near_wear"][where].astype(float) >= cut)]
    bits = np.unpackbits(z[f"{tag}_masks"], axis=0, count=len(IDS)).astype(bool)[cfg]
    if arm == ARM["permuted"]:
        bits = bits[z[f"{tag}_perm_order"]]
    return cand[on & bits]


def totals(a, T, mode):
    """Actions, failures, operating cycles and late cycles by walking through the episodes (integers)."""
    n = f = o = late = 0
    for x, t, m in zip(a.tolist(), T.tolist(), mode.tolist()):
        if x < 0:
            f, o = f + 1, o + t
            continue
        n += 1
        late += max(t - 1 - x - 15, 0)
        if m in WEAR_RELATED:
            o += x + 1
        else:
            f, o = f + 1, o + t
    return n, f, o, late


def cost20(n, f, ratio):
    return 22 * n + (20 * ratio + 10) * f                             # 20 x cost


def check_unit(path):
    with np.load(path, allow_pickle=False) as f:
        z = {k: f[k] for k in f.files}
    rec, cut = z["rec"], z["cut"]
    for i in range(len(rec)):
        _, _, arm, _, cfg, h, _ = rec[i].tolist()
        for tag in ("val", "ev"):
            got = actions(z, tag, cycles(z, tag, arm, cfg, h, cut[i]))
            bad["first_actions"] += int(not np.array_equal(got, z[f"act_{tag}"][i]))
            done["first_actions"] += 1
    T, mode = z["T_val"], z["mode_val"]
    memo = {}

    def tot(arm, cfg, h, c=np.nan):
        key = (arm, cfg, h, None if c != c else c)
        if key not in memo:
            memo[key] = totals(actions(z, "val", cycles(z, "val", arm, cfg, h, c)), T, mode)
        return memo[key]

    def best(items, ratio):
        """items: (sort suffix, totals); order: corrected cost rate, B15, then the suffix."""
        return min(items, key=lambda it: (Fraction(cost20(it[1][0], it[1][1], ratio), it[1][2]), Fraction(it[1][3], it[1][2]), it[0]))
    near, rul, cand = z["val_near"].astype(np.int64), z["val_near_rul"], z["val_cand"].astype(np.int64)
    where = np.searchsorted(near, cand)
    for ratio in (5, 10, 20):
        want = {(int(r[2]), int(r[3])): r for r in rec if r[0] == 0 and r[1] == ratio}
        fine = [((h,), tot(ARM["fine"], -1, h)) for h in M["h_fine"]]
        for arm, items in (("fine", fine), ("ungated", [x for x in fine if x[0][0] in HS])):
            bad["selections"] += int(best(items, ratio)[0][0] != want[(ARM[arm], -1)][5])
            done["selections"] += 1
        for fam in range(4):
            for arm in ("gate", "permuted"):
                items = [((h, RANK[c], c), tot(ARM[arm], c, h)) for c in np.flatnonzero(FAM_OF == fam).tolist() for h in HS]
                (h, _, c), t = best(items, ratio)
                w = want[(ARM[arm], fam)]
                bad["selections"] += int((c, h) != (w[4], w[5]))
                done["selections"] += 1
                if arm == "gate":
                    near_h = min(fine, key=lambda it: (abs(it[1][0] - t[0]), Fraction(cost20(it[1][0], it[1][1], ratio), it[1][2]), it[0]))[0][0]
                    bad["selections"] += int(near_h != want[(ARM["matched"], fam)][5])
                    done["selections"] += 1
            k, items = int((FAM_OF == fam).sum()), []
            for h in HS:
                w = np.sort(z["val_near_wear"][where][rul[where] <= h].astype(float))
                for j in range(k):
                    if len(w):                                       # linear interpolation between order statistics
                        pos = (len(w) - 1) * ((j + 1) / (k + 1))
                        lo = int(np.floor(pos))
                        c = w[lo] + (pos - lo) * (w[min(lo + 1, len(w) - 1)] - w[lo])
                    else:
                        c = np.inf
                    items.append(((h, j), tot(ARM["wear"], -1, h, float(c))))
            (h, j), _ = best(items, ratio)
            w = want[(ARM["wear"], fam)]
            bad["selections"] += int((h, j) != (w[5], w[6]))
            done["selections"] += 1


def rate_table(s, n):
    """Per replicate and record of the baseline cell: actions and lead sums by group, and pool totals."""
    out = []
    for r in range(n):
        with np.load(RUN / f"raw/scenario_{s}/rep_{r:03d}.npz", allow_pickle=False) as z:
            out.append((z["rec"], z["act_ev"], z["T_ev"], z["mode_ev"]))
    return out


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1.0, abs(b))


def compare(s, n, name_of):
    """Contrasts of analyze.py against sums over episodes, for the baseline, the mode shares and the prevention cells."""
    data = rate_table(s, n)
    base = [np.flatnonzero(x[0][:, 0] == 0) for x in data]
    fams = M["families"]
    ctrl = {"matched": "matched", "raw_wear": "wear", "permuted": "permuted", "ungated": "ungated", "fine": "fine"}

    def value(r, i, ratio, share=None, cell=(1.0, 0.0, 0)):
        _, A, T, mode = data[r]
        cost, cyc = [0.0, 0.0], [0.0, 0.0]
        num = [0, 0]
        for a, t, m in zip(A[i].tolist(), T.tolist(), mode.tolist()):
            g = 0 if m in WEAR_RELATED else 1
            lead = t - 1 - a
            q = 0.0 if a < 0 else (cell[0] if lead >= cell[2] else 0.0) if g == 0 else cell[1]
            cost[g] += (1.1 if a >= 0 else 0.0) + (1 - q) * (ratio + 0.5)
            cyc[g] += t - q * lead
            num[g] += 1
        w = (1.0, 1.0) if share is None else (share * len(T) / num[0], (1 - share) * len(T) / num[1])
        return (w[0] * cost[0] + w[1] * cost[1]) / (w[0] * cyc[0] + w[1] * cyc[1])

    def find(r, cell, ratio, arm, fam):
        rec = data[r][0]
        k = np.flatnonzero((rec[:, 0] == cell) & (rec[:, 1] == ratio) & (rec[:, 2] == ARM[arm]) & (rec[:, 3] == fam))
        assert len(k) == 1
        return int(k[0])
    assert all(len(b) == len(base[0]) for b in base)
    jobs = name_of(s)
    series = {}
    for label, table, share, cell, sel in jobs:
        for key, row in table.items():
            ratio, fam = int(key.split("|")[0]), fams.index(key.split("|")[1])
            for name, arm in ctrl.items():
                if name not in row:
                    continue
                d = np.array([value(r, find(r, sel, ratio, arm, fam if arm in ("matched", "wear", "permuted") else -1), ratio, share, cell)
                              - value(r, find(r, sel, ratio, "gate", fam), ratio, share, cell) for r in range(n)])
                bad["contrasts"] += int(not close(float(d.mean()), row[name]["mean"]) or int((d > 0).sum()) != row[name]["replicates_gate_cheaper"])
                done["contrasts"] += 1
                series[(label, key, name)] = d
    return series


def tables(s):
    R = RUN / "results"
    read = lambda n: json.loads((R / n).read_text(encoding="utf-8"))    # noqa: E731
    if s:
        return [("scenario", read(f"scenario_{s}.json")["contrasts"], None, (1.0, 0.0, 0), 0)]
    comp, prev = read("composition.json"), read("prevention.json")
    jobs = [("baseline", read("secondary.json"), None, (1.0, 0.0, 0), 0)]
    jobs += [(f"share {x}", comp[x], float(x), (1.0, 0.0, 0), 0) for x in ("0.35", "0.386", "0.5")]
    for k, v in prev.items():
        a, b, c, kind = k.split("|")
        cell = (float(a), float(b), int(c))
        jobs.append((k, v["contrasts"], None, cell, [tuple(x) for x in M["cells"]].index(cell) if kind == "reselected" else 0))
    return jobs


plan = {int(k): v for k, v in M["plan"].items()}
for s, n in plan.items():
    for r in range(min(n, arg.reps) if arg.reps else n):
        check_unit(RUN / f"raw/scenario_{s}/rep_{r:03d}.npz")
    print("senaryo", s, "ham kontroller bitti", bad, flush=True)
rng = np.random.default_rng(20261229)
for s, n in plan.items():
    if s and not (RUN / f"results/scenario_{s}.json").is_file():
        continue
    series = compare(s, n, tables)
    if s == 0:
        prim = json.loads((RUN / "results/primary.json").read_text(encoding="utf-8"))["cells"]
        for key, row in prim.items():
            for name in ("matched", "raw_wear"):
                d = series[("baseline", key, name)]
                hits = sum(int((rng.choice([-1.0, 1.0], (10000, n)) @ d / n >= d.mean() - 1e-15).sum()) for _ in range(10))
                p = (hits + 1) / 100001
                se = np.sqrt(max(p * (1 - p), 1e-5) / 1e5)
                bad["p_values"] += int(abs(p - row[name]["p"]) > 6 * se)
                done["p_values"] += 1
                m = d[rng.integers(0, n, (10000, n))].mean(1)
                lo, hi = np.quantile(m, [0.025, 0.975])
                bad["intervals"] += int(max(abs(lo - row[name]["ci"][0]), abs(hi - row[name]["ci"][1])) > 0.15 * d.std(ddof=1) / np.sqrt(n))
                done["intervals"] += 1
    print("senaryo", s, "sonuclar karsilastirildi", bad, flush=True)
res = {"checked": done, "differences": bad, "verdict": "PASS" if not any(bad.values()) else "FAIL"}
(RUN / "results").mkdir(exist_ok=True)
(RUN / "results/recompute.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
print(json.dumps(res))
