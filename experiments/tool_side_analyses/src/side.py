"""Analyses that do not use the nested replicates: protocol items A1, B1, B4, D1, F2, F3, G1 (r0 part) and I1.

    python side.py a1 | b1 | d1 | f | i1

A1, F3 and G1 use the stored r0 pools, masks and selections and import the accounting of run_r1.py. No new pool is drawn.
"""
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

RUN = Path(__file__).resolve().parents[1]
EXP = RUN.parent
ROOT = EXP.parent
sys.path.insert(0, str(EXP / "tool_mode_aware_plan/src"))
OUT = RUN / "results"
K_FAIL = {5: 5.5, 10: 10.5, 20: 20.5}                                 # corrective cost + 0.05 x 10 downtime cycles
P_ACT = 1.1                                                           # preventive cost + 0.05 x 2 downtime cycles


def save(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("yazildi:", name)


def load_r0():
    import run_r1 as R
    pools = {}
    for kind, seeds in (("validation", R.r0.VAL_SEEDS), ("evaluation", R.r0.EVAL_SEEDS)):
        for sd in seeds:
            pl = R.pool_from_npz(R.E5 / f"raw/pools/{kind}_{sd}.npz")
            with np.load(R.E5 / f"raw/masks/{kind}_{sd}.npz", allow_pickle=False) as z:
                pools[(kind, sd)] = R.Candidates(pl, z["rul"], z["cand"], z["masks"])
    return R, pools


def sums(pool, a):
    """Actions and total lead on affectable (a) and unaffected (u) episodes: everything both rules need."""
    act, lead = a >= 0, np.where(a >= 0, pool.T - 1 - a, 0)
    return {"na": int((act & pool.aff).sum()), "nu": int((act & ~pool.aff).sum()), "la": int(lead[pool.aff].sum()), "lu": int(lead[~pool.aff].sum()),
            "by_mode": np.bincount(pool.mode[act], minlength=5).tolist()}


def rates(s, E, L0, ratio):
    """Cost rate under the original rule, with the failures put back, and with the cycles put back as well."""
    k, p = K_FAIL[ratio], P_ACT
    c_o, t_o = E * k - (s["na"] + s["nu"]) * (k - p), L0 - s["la"] - s["lu"]
    return c_o / t_o, (c_o + s["nu"] * k) / t_o, (c_o + s["nu"] * k) / (t_o + s["lu"])


def a1():
    R, pools = load_r0()
    ug, H = np.searchsorted(R.H_FINE, R.H_SEL), R.H_SEL
    hh, rank = np.tile(H, (31, 1)).ravel(), np.tile(R.CFG_RANK[:, None], (1, 10)).ravel()
    rows = []
    for vs in R.r0.VAL_SEEDS:
        v = pools[("validation", vs)]
        flat = v.gate.reshape(-1, v.pool.E)
        x15 = R.score_original(v.pool, flat)["x15"]
        acc = {"original": (R.score_original(v.pool, v.fine[ug]), R.score_original(v.pool, flat)), "corrected": (R.score(v.pool, v.fine[ug]), R.score(v.pool, flat))}
        for rule, (u, g) in acc.items():
            for ri, ratio in enumerate((5, 10, 20)):
                hu = int(H[R.pick(u["rate"][:, ri], H)])
                for f, fam in enumerate(R.FAMILIES):
                    sel = np.flatnonzero(np.repeat(R.CFG_FAM == f, 10))
                    b = int(sel[R.pick(g["rate"][sel, ri], x15[sel], hh[sel], rank[sel])])
                    for es in R.r0.EVAL_SEEDS:
                        e = pools[("evaluation", es)]
                        sg, su = R.score(e.pool, e.gate[b // 10, b % 10]), R.score(e.pool, e.fine[hu + 1])
                        rows.append({"rule": rule, "validation": vs, "evaluation": es, "ratio": ratio, "family": fam, "config": R.CFG_ID[b // 10], "h": int(H[b % 10]), "ungated_h": hu,
                                     "gate_rate": float(sg["rate"][0, ri]), "ungated_rate": float(su["rate"][0, ri]), "gate_actions": float(sg["n_p"][0]), "ungated_actions": float(su["n_p"][0]),
                                     "gate_b15": float(sg["b15"][0]), "ungated_b15": float(su["b15"][0])})
    out = {}
    for rule in ("original", "corrected"):
        for ratio in (5, 10, 20):
            for fam in R.FAMILIES:
                q = [r for r in rows if (r["rule"], r["ratio"], r["family"]) == (rule, ratio, fam)]
                one = {r["validation"]: r for r in q}
                d = np.mean([r["gate_rate"] - r["ungated_rate"] for r in q])
                out[f"{rule}|{ratio}|{fam}"] = {"config": [one[v]["config"] for v in R.r0.VAL_SEEDS], "h": [one[v]["h"] for v in R.r0.VAL_SEEDS], "ungated_h": [one[v]["ungated_h"] for v in R.r0.VAL_SEEDS],
                    "gate_rate": float(np.mean([r["gate_rate"] for r in q])), "ungated_rate": float(np.mean([r["ungated_rate"] for r in q])), "difference": float(d),
                    "difference_percent": float(100 * d / np.mean([r["ungated_rate"] for r in q])), "gate_actions": float(np.mean([r["gate_actions"] for r in q])),
                    "ungated_actions": float(np.mean([r["ungated_actions"] for r in q])), "gate_b15": float(np.mean([r["gate_b15"] for r in q])), "ungated_b15": float(np.mean([r["ungated_b15"] for r in q]))}
    signs = {rule: [int(np.sign(out[f"{rule}|{ratio}|{fam}"]["difference"])) for ratio in (5, 10, 20) for fam in R.FAMILIES] for rule in ("original", "corrected")}
    save("a1_selection_replay.json", {"cells": out, "gate_cheaper_cells": {k: v.count(-1) for k, v in signs.items()},
                                      "directions_that_differ": sum(a != b for a, b in zip(*signs.values())), "rows": len(rows)})


def b1():
    """Failure frequency per cycle by tool-wear band, and the first-failure share that the AI4I frequencies imply."""
    import csv as _csv
    modes, edges = ["TWF", "OSF", "HDF", "PWF", "RNF"], np.array([0, 50, 100, 150, 200, 1e9])
    rows = list(_csv.DictReader(open(ROOT / "data/ai4i2020.csv", encoding="utf-8")))
    wear = np.array([float(r["Tool wear [min]"]) for r in rows])
    flag = {m: np.array([int(r[m]) for r in rows]) for m in modes}
    typ = np.array([{"L": 0, "M": 1, "H": 2}[r["Type"]] for r in rows])
    band = np.digitize(wear, edges) - 1
    ai4i = [{"rows": int((band == b).sum()), **{m: int(flag[m][band == b].sum()) for m in modes}} for b in range(5)]
    sim = [{"cycles": 0, **{m: 0 for m in modes}} for _ in range(5)]
    first, episodes = {m: 0 for m in modes}, 0
    for f in sorted((EXP / "tool_shared_pools/raw/calibration").glob("*.npz")):
        with np.load(f, allow_pickle=False) as z:
            w, T, md = z["X"][:, 5], z["Ts"], z["modes"].astype(str)
        bw, end = np.digitize(w, edges) - 1, np.cumsum(T) - 1
        for b in range(5):
            sim[b]["cycles"] += int((bw == b).sum())
        for e, m in zip(end, md):
            sim[bw[e]][m] += 1
            first[m] += 1
            episodes += 1
    # competing risks: a tool of type k gains 2, 3 or 5 min per cycle; mode hazards per band and type are the AI4I row frequencies
    inc, share = np.array([2.0, 3.0, 5.0]), np.array([(typ == k).mean() for k in range(3)])
    implied = {m: 0.0 for m in modes}
    fine = np.array([0, 25, 50, 75, 100, 125, 150, 175, 200, 205, 210, 215, 220, 230, 240, 1e9])
    fb = np.digitize(wear, fine) - 1
    hz = np.zeros((3, len(fine) - 1, 5))
    for k in range(3):
        for b in range(len(fine) - 1):
            on = fb == b
            for j, m in enumerate(modes):                                # HDF, PWF and RNF do not depend on wear: pooled over bands
                sel = (on & (typ == k)) if m == "OSF" else on if m == "TWF" else np.ones(len(rows), bool)
                hz[k, b, j] = flag[m][sel].mean() if sel.any() else np.nan
    for k in range(3):
        alive, w = share[k], 0.0
        for _ in range(400):
            w += inc[k]
            b = min(np.digitize(w, fine) - 1, len(fine) - 2)
            h = np.nan_to_num(hz[k, b], nan=1.0)
            tot = h.sum()
            stop = min(tot, 1.0)
            for j, m in enumerate(modes):
                implied[m] += alive * stop * h[j] / tot if tot > 0 else 0.0
            alive *= 1 - stop
    tot = sum(first.values())
    lab = {m: int(flag[m].sum()) for m in modes}
    calib = json.loads((EXP / "tool_shared_pools/metrics/calibration_summary.json").read_text(encoding="utf-8"))
    save("b1_wear_bands.json", {"edges": [0, 50, 100, 150, 200, None], "ai4i": ai4i, "simulated": sim, "episodes": episodes,
        "share_wear_related": {"ai4i_mode_labels": (lab["TWF"] + lab["OSF"]) / sum(lab.values()), "simulated_first_failure": (first["TWF"] + first["OSF"]) / tot,
                               "implied_by_ai4i_row_frequencies_with_first_failure_stopping": (implied["TWF"] + implied["OSF"]) / sum(implied.values())},
        "ai4i_labels": lab, "simulated_first_failures": first, "implied_shares": {m: implied[m] / sum(implied.values()) for m in modes},
        "unaffected_hazard_per_cycle_ai4i": float((flag["HDF"] + flag["PWF"] + flag["RNF"]).mean()), "b4_rate_ratios": calib["rate_ratios"], "b4_window": [0.20, 5.00],
        "rows_with_wear_above_200": int((wear > 200).sum()), "ai4i_wear_mean": float(wear.mean())})


def d1():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
    from sklearn.model_selection import train_test_split
    sys.path.insert(0, str(ROOT / "code"))
    from common import FEATS, load_ai4i
    df = load_ai4i()
    X, out, thr = df[FEATS].values, {}, [0.05, 0.10, 0.20, 0.30, 0.50]
    for mode in ("TWF", "OSF", "HDF", "PWF", "RNF", "Machine failure"):
        y, res = df[mode].values.astype(int), []
        for seed in range(5):
            a, b, ya, yb = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)
            rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced", n_jobs=1, random_state=seed, oob_score=True).fit(a, ya)
            p, q = rf.predict_proba(b)[:, 1], np.nan_to_num(rf.oob_decision_function_[:, 1])
            pr, rc, th = precision_recall_curve(ya, q)
            f1 = 2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-12)
            t_oob = float(th[int(np.argmax(f1))])
            row = {"seed": seed, "positives": int(yb.sum()), "auroc": float(roc_auc_score(yb, p)), "ap": float(average_precision_score(yb, p)), "oob_threshold": t_oob, "at": {}}
            for name, t in [(f"{t:.2f}", t) for t in thr] + [("oob", t_oob)]:
                hit = p >= t
                tp = int((hit & (yb == 1)).sum())
                pc, re = (tp / hit.sum() if hit.any() else 0.0), tp / yb.sum()
                row["at"][name] = {"precision": float(pc), "recall": float(re), "f1": float(2 * pc * re / (pc + re)) if tp else 0.0, "flagged": int(hit.sum()), "true": tp}
            old = json.loads((ROOT / f"results/risk/u_RF_{mode.replace(' ', '_')}_{seed}.json").read_text(encoding="utf-8"))
            row["matches_r0"] = bool(abs(old["auroc"] - row["auroc"]) < 1e-9 and abs(old["f1"] - row["at"]["0.50"]["f1"]) < 1e-9)
            res.append(row)
        keys = list(res[0]["at"])
        out[mode] = {"positives_all": int(y.sum()), "positives_test": res[0]["positives"], "auroc": float(np.mean([r["auroc"] for r in res])), "ap": float(np.mean([r["ap"] for r in res])),
                     "oob_threshold": [r["oob_threshold"] for r in res], "matches_r0": all(r["matches_r0"] for r in res),
                     "mean": {k: {m: float(np.mean([r["at"][k][m] for r in res])) for m in ("precision", "recall", "f1", "flagged", "true")} for k in keys},
                     "sd": {k: {m: float(np.std([r["at"][k][m] for r in res])) for m in ("precision", "recall", "f1")} for k in keys}}
        print(mode, out[mode]["matches_r0"], flush=True)
    save("d1_threshold_metrics.json", out)


def f():
    R, pools = load_r0()
    cfg, acc = {c: i for i, c in enumerate(R.CFG_ID)}, defaultdict(list)
    used, by_h = defaultdict(list), defaultdict(set)
    for row in csv.DictReader(open(R.COR / "processed/mechanism_corrected_evaluation_rows.csv", encoding="utf-8")):
        if row["ratio"] == "2":
            continue
        ratio, fam, e = int(row["ratio"]), row["family"], pools[("evaluation", int(row["evaluation_seed"]))]
        E, L0 = e.pool.E, int(e.pool.T.sum())
        arms = {"gate": e.gate[cfg[row["config_id"]], int(np.flatnonzero(R.H_SEL == int(row["h"]))[0])], "ungated": e.fine[int(row["ungated_h"]) + 1], "matched": e.fine[int(row["matched_h"]) + 1]}
        val = {}
        for arm, a in arms.items():
            s = sums(e.pool, a)
            val[arm] = rates(s, E, L0, ratio)
            assert abs(val[arm][2] - float(row[f"{arm}_cost_rate"])) < 1e-12
            used[(ratio, fam, arm)].append((s["na"], s["nu"], s["la"], s["lu"], *s["by_mode"]))
            by_h[(ratio, fam, arm)].add(int(row["h"] if arm == "gate" else row[f"{arm}_h"]))
        for ctrl in ("ungated", "matched"):
            acc[(ratio, fam, ctrl)].append([val["gate"][i] - val[ctrl][i] for i in range(3)])
    dec = {}
    for (ratio, fam, ctrl), v in acc.items():
        o, u, c = np.mean(v, axis=0)
        dec[f"{ratio}|{fam}|{ctrl}"] = {"original": float(o), "effect_of_restored_failures": float(u - o), "effect_of_returned_cycles": float(c - u), "corrected": float(c)}
    save("f3_decomposition.json", {"contrasts": dec, "original_adverse": sum(v["original"] > 0 for v in dec.values()), "corrected_adverse": sum(v["corrected"] > 0 for v in dec.values()),
                                   "changed": sum(v["original"] * v["corrected"] < 0 for v in dec.values())})
    names = ["affectable", "unaffected", "lead_affectable", "lead_unaffected", "TWF", "OSF", "HDF", "PWF", "RNF"]
    save("g1_r0_actions.json", {f"{r}|{fam}|{arm}": {"h": sorted(by_h[(r, fam, arm)]), **dict(zip(names, np.mean(v, axis=0).round(4).tolist()))} for (r, fam, arm), v in used.items()})
    # F2: break-even lead of one action, and break-even affectable share of mode-blind suppression
    L = [int(e.pool.T.sum()) / e.pool.E for (kind, _), e in pools.items() if kind == "evaluation"]
    rate = {r: float(np.mean([rates({"na": 0, "nu": 0, "la": 0, "lu": 0}, e.pool.E, int(e.pool.T.sum()), r)[2] for (kind, _), e in pools.items() if kind == "evaluation"])) for r in (5, 10, 20)}
    save("f2_thresholds.json", {"mean_life": float(np.mean(L)), "no_action_rate": rate, "break_even_lead_cycles": {r: (K_FAIL[r] - P_ACT) / rate[r] for r in rate},
                                "p_over_k": {r: P_ACT / K_FAIL[r] for r in rate}, "share_at_h_over_L": {str(x): {r: (P_ACT / K_FAIL[r]) / (1 - x) for r in rate} for x in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)}})


def i1():
    """Replay of the 100,000 recorded bootstrap replicates of study 2; smallest nonzero denominators."""
    src = EXP / "multi_component_repair"
    cfg = json.loads((src / "config.lock.json").read_text(encoding="utf-8"))
    comps, cen = ("counter", "risk", "action"), {}
    for cell in cfg["cells"]:
        with np.load(src / f"processed/validation_{cell}.npz", allow_pickle=False) as z:
            for c in comps:
                d = np.asarray(z[f"cost_{c}"], float) - np.asarray(z["cost_signed"], float)
                cen[f"{cell}:{c}"] = d - np.mean(d)
    B, ns = int(cfg["bootstrap_replicates"]), cfg["namespaces"]["bootstrap"]
    mx = np.zeros(B)
    den = {k: np.empty(B) for k in cen}
    for cell in cfg["cells"]:
        n = len(cen[f"{cell}:counter"])
        for lo in range(0, B, 2000):
            idx = np.empty((2000, n), dtype=np.int64)
            for i in range(2000):
                raw = "|".join(str(p) for p in (ns, "cal1_precision", lo + i, cell)).encode("utf-8")
                idx[i] = np.random.default_rng(int.from_bytes(hashlib.sha256(raw).digest()[:8], "little") & 0xFFFFFFFF).integers(0, n, n)
            for c in comps:
                x = cen[f"{cell}:{c}"][idx]
                d = np.std(x, axis=1, ddof=1) / np.sqrt(n)
                den[f"{cell}:{c}"][lo:lo + 2000] = d
                t = np.divide(np.abs(np.mean(x, axis=1)), d, out=np.zeros(2000), where=d > 1e-15)
                mx[lo:lo + 2000] = np.maximum(mx[lo:lo + 2000], t)
    stored = np.concatenate([np.load(b)["max_stats"] for b in sorted((src / "bootstrap/cal1_precision").glob("*.npz"))])
    out = {}
    for k, d in den.items():
        full, zero = float(np.std(cen[k], ddof=1) / np.sqrt(len(cen[k]))), int((np.abs(cen[k] + 0 - cen[k][np.argmax(np.bincount(np.unique(cen[k], return_inverse=True)[1])[np.unique(cen[k], return_inverse=True)[1]])]) < 1e-12).sum())
        real = d[d > 1e-9]
        out[k] = {"full_sample_se": full, "identical_differences_of_100": zero, "smallest_nonzero": float(d[d > 0].min()), "smallest_above_rounding": float(real.min()), "ratio_smallest_above_rounding_to_full": float(real.min() / full),
                  "replicates_at_rounding_level": int((d <= 1e-9).sum()), "replicates_below_5_percent": int((d < 0.05 * full).sum()), "replicates_below_10_percent": int((d < 0.10 * full).sum())}
    save("i1_denominators.json", {"replay_equals_record": bool(np.array_equal(mx, stored)), "critical_value": float(np.quantile(mx, 0.95)), "replicates": B, "contrasts": out,
                                  "smallest_nonzero_overall": min(v["smallest_nonzero"] for v in out.values()), "replicates_with_any_rounding_level": int(np.any(np.stack([d <= 1e-9 for d in den.values()]), axis=0).sum())})


if __name__ == "__main__":
    for name in sys.argv[1:]:
        {"a1": a1, "b1": b1, "d1": d1, "f": f, "i1": i1}[name]()
