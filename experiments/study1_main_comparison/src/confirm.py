"""Confirmatory comparison of protocol V2, Section 2, and the separate recomputation behind it.

    python confirm.py recompute    selection and cost of every main policy from the raw files, exact integers, no code of renewal.py
    python confirm.py test         sign-flip tests, Holm adjustment, intervals, results/confirmatory.json
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

import numpy as np

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[1]
H = [2, 3, 5, 8, 12, 16, 20, 24, 32, 40]
SIZE = [1, 6, 9, 15]
FAMILY = ["abs_top2", "signed_top", "signed_share", "wear_reset"]
K20 = {5: 110, 10: 210, 20: 410}                                       # twenty times the cost of a failure
SEED_FLIP, N_FLIP = 2722000001, 99999


def names():
    import csv
    ids = json.loads((ROOT / "experiments/study1_first_replicates/manifest.json").read_text(encoding="utf-8"))["config_ids"]
    del csv
    return ids


def episodes(z, tag):
    """One record per episode: life, candidate cycles as (cycle, predicted life, wear, gate decisions), near cycles as (cycle, predicted life)."""
    T = z[f"T_{tag}"].astype(int).tolist()
    start = np.concatenate([[0], np.cumsum(T)]).tolist()
    bits = np.unpackbits(z[f"{tag}_masks"], axis=0)[:31]
    near, rul = z[f"{tag}_near"].astype(int), z[f"{tag}_near_rul"]
    where = {int(n): i for i, n in enumerate(near)}
    eps = [{"T": t, "near": [], "cand": []} for t in T]
    e = np.searchsorted(start, near, side="right") - 1
    for n, ei, r in zip(near.tolist(), e.tolist(), rul.tolist()):
        eps[ei]["near"].append((n - start[ei], r))
    wear = z[f"{tag}_near_wear"]
    c = z[f"{tag}_cand"].astype(int).tolist()
    for j, n in enumerate(c):
        i = where[n]
        ei = int(e[i])
        eps[ei]["cand"].append((n - start[ei], float(rul[i]), float(wear[i]), bits[:, j]))
    return eps


def tally(eps, rule):
    """Actions, failures, cycles and the early burden (cycles of lead beyond 15) when `rule` names the first cycle of an action."""
    act = fail = cyc = early = 0
    for ep in eps:
        t = rule(ep)
        if t is None:
            fail += 1
            cyc += ep["T"]
        else:
            act += 1
            cyc += t + 1
            early += max(0, ep["T"] - 1 - t - 15)
    return act, fail, cyc, early


def rate(x, ratio):
    return Fraction(22 * x[0] + K20[ratio] * x[1], 20 * x[2])


def burden(x, eps):
    """Tie rule of protocol V1: early cycles per operating cycle of the account."""
    return Fraction(x[3], x[2])


def first_near(h):
    return lambda ep: next((t for t, r in ep["near"] if r <= h), None)


def first_gate(i, h):
    return lambda ep: next((t for t, r, w, b in ep["cand"] if r <= h and b[i]), None)


def first_wear(cut, h):
    return lambda ep: next((t for t, r, w, b in ep["cand"] if r <= h and w >= cut), None)


def recompute(job):
    s, r, ids = job
    z = np.load(RUN / f"raw/scenario_{s}/rep_{r:03d}.npz")
    val, ev = episodes(z, "val"), episodes(z, "ev")
    order = sorted(range(31), key=lambda i: ids[i])
    rank = {i: k for k, i in enumerate(order)}
    fam = [f for f, n in enumerate(SIZE) for _ in range(n)]
    fine = {h: tally(val, first_near(h)) if h >= 0 else tally(val, lambda ep: None) for h in range(-1, 61)}
    gate = {(i, h): tally(val, first_gate(i, h)) for i in range(31) for h in H}
    cand = [(q[1], q[2]) for ep in val for q in ep["cand"]]
    cr, cw = np.array([q[0] for q in cand]), np.array([q[1] for q in cand])
    out = {}
    for ratio in (5, 10, 20):
        u = min(H, key=lambda h: (rate(fine[h], ratio), burden(fine[h], val), h))
        out[f"{ratio}|ungated|-1"] = (u, float(rate(tally(ev, first_near(u)), ratio)))
        for f in range(4):
            mine = [k for k in gate if fam[k[0]] == f]
            g = min(mine, key=lambda k: (rate(gate[k], ratio), burden(gate[k], val), k[1], rank[k[0]]))
            out[f"{ratio}|gate|{f}"] = (g[1], float(rate(tally(ev, first_gate(*g)), ratio)))
            m = min(fine, key=lambda h: (abs(fine[h][0] - gate[g][0]), rate(fine[h], ratio), h))
            out[f"{ratio}|matched|{f}"] = (m, float(rate(tally(ev, first_near(m) if m >= 0 else (lambda ep: None)), ratio)))
    for f in range(4):
        cuts = {}
        for h in H:
            sel = cw[cr <= h]
            for j in range(SIZE[f]):
                cuts[j, h] = float(np.quantile(sel, (j + 1) / (SIZE[f] + 1))) if len(sel) else float("inf")
        w = {k: tally(val, first_wear(c, k[1])) for k, c in cuts.items()}
        for ratio in (5, 10, 20):
            b = min(w, key=lambda k: (rate(w[k], ratio), burden(w[k], val), k[1], k[0]))
            out[f"{ratio}|wear|{f}"] = (b[1], float(rate(tally(ev, first_wear(cuts[b], b[1])), ratio)))
    return s, r, out


def flip_p(d, *ns):
    rng, n, obs, hits = np.random.default_rng([SEED_FLIP, *ns]), len(d), d.mean(), 0
    for lo in range(0, N_FLIP, 9999):
        m = min(9999, N_FLIP - lo)
        hits += int(((rng.integers(0, 2, (m, n)) * 2 - 1) @ d / n >= obs - 1e-15).sum())
    return (hits + 1) / (N_FLIP + 1)


def holm(p):
    order, out, run = np.argsort(p, kind="stable"), np.empty(len(p)), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - k) * p[i]))
        out[i] = run
    return out


def main():
    rows = json.loads((RUN / "results/renewal_rows.json").read_text(encoding="utf-8"))
    if sys.argv[1] == "recompute":
        ids = names()
        jobs = [(x["s"], x["r"], ids) for x in rows][:: int(sys.argv[2]) if len(sys.argv) > 2 else 1]
        ref = {(x["s"], x["r"]): x for x in rows}
        bad, worst, n = [], 0.0, 0
        with ProcessPoolExecutor(4) as ex:
            for s, r, out in ex.map(recompute, jobs, chunksize=2):
                for key, (h, v) in out.items():
                    ratio, arm, f = key.split("|")
                    name = arm if f == "-1" else f"{arm}|{f}"
                    ri = (5, 10, 20).index(int(ratio))
                    d = abs(v - ref[s, r]["rate"][name][ri])
                    worst, n = max(worst, d), n + 1
                    if d > 1e-12 or h != ref[s, r]["h"][name][ri]:
                        bad.append([s, r, key, h, ref[s, r]["h"][name][ri], v, ref[s, r]["rate"][name][ri]])
        text = json.dumps({"replicates": len(jobs), "policies": n, "differences": len(bad), "worst_abs_difference": worst, "examples": bad[:20]}, indent=1)
        (RUN / "results/recompute.json").write_text(text + "\n", encoding="utf-8", newline="\n")
        print(text)
        return
    q = [x for x in rows if x["s"] == 0]
    boot = np.random.default_rng(2722000002).integers(0, len(q), (10000, len(q)))
    cells, p = {}, []
    for ri, ratio in enumerate((5, 10, 20)):
        for f in range(4):
            g = np.array([x["rate"][f"gate|{f}"][ri] for x in q])
            row = {}
            for k, c in enumerate(("matched", "wear")):
                d = np.array([x["rate"][f"{c}|{f}"][ri] for x in q]) - g
                ctrl = d + g
                row[c] = {"percent": float(100 * d.mean() / ctrl.mean()), "ci": np.percentile(100 * d[boot].mean(1) / ctrl[boot].mean(1), [2.5, 97.5]).tolist(),
                          "p": flip_p(d, ri, f, k), "gate_cheaper": int((d > 0).sum()), "equal": int((d == 0).sum())}
            row["p"] = max(row["matched"]["p"], row["wear"]["p"])
            cells[f"{ratio}|{FAMILY[f]}"] = row
            p.append(row["p"])
    for row, h in zip(cells.values(), holm(np.array(p))):
        row["p_holm"], row["passes"] = float(h), bool(h <= 0.05)
    out = {"replicates": len(q), "passes": sum(x["passes"] for x in cells.values()), "cells": cells}
    (RUN / "results/confirmatory.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("replicates", len(q), "passes", out["passes"])
    for k, x in cells.items():
        print(f"{k:16s} matched {x['matched']['percent']:+.2f} [{x['matched']['ci'][0]:+.2f},{x['matched']['ci'][1]:+.2f}] {x['matched']['gate_cheaper']:3d}"
              f"  wear {x['wear']['percent']:+.2f} [{x['wear']['ci'][0]:+.2f},{x['wear']['ci'][1]:+.2f}] {x['wear']['gate_cheaper']:3d}  p {x['p']:.4f} holm {x['p_holm']:.4f}")


if __name__ == "__main__":
    main()
