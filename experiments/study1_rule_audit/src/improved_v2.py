"""Items N7, N8 and N10 of protocol Amendment 1: quality of the forests, tuning on separate data, gates with better models.

    python improved.py tune        N7 and N8, four processes, results/tuning.json (written once)
    python improved.py smoke       one replicate of N10 with engineering seeds
    python improved.py run A B     replicates A to B-1 of N10
    python improved.py summary     means and intervals, results/improved_v2.json
"""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[1]
V1 = ROOT / "experiments/study1_first_replicates"
sys.path.insert(0, str(V1 / "src"))
import run_r1 as R  # noqa: E402  (sets one thread per process)
import fast_shap  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier  # noqa: E402
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedShuffleSplit  # noqa: E402

RATIOS, H = (5, 10, 20), R.H_SEL
TUNE, BASE = 2709000000, 2730000000
SETS = ("any_v1", "any_tuned", "wear_labels", "cause_forecast")
FAMS = ("abs_top2", "signed_top", "signed_share", "wear_reset", "direct")
SIZE = (1, 6, 9, 15, 9)
MODES = ["TWF", "OSF", "HDF", "PWF", "RNF"]


def score(pool, rows):
    """Renewal rule: every replacement ends the account of a tool."""
    return R.score(pool, rows, (1.0, 1.0, 0))


def stack(eps):
    return np.vstack([e["X"] for e in eps]), np.concatenate([e["rul"] for e in eps])


# ---------------------------------------------------------------- tuning

def life_settings():
    rng = np.random.default_rng(2709)
    out = [{"learning_rate": 0.08, "max_iter": 400, "max_leaf_nodes": 31, "min_samples_leaf": 20, "l2_regularization": 0.0}]
    for _ in range(40):
        out.append({"learning_rate": float(10 ** rng.uniform(-2, np.log10(0.2))), "max_iter": int(rng.integers(100, 801)), "max_leaf_nodes": int(rng.integers(7, 64)),
                    "min_samples_leaf": int(rng.integers(20, 201)), "l2_regularization": float(rng.choice([0.0, 0.1, 1.0, 10.0]))})
    return out


def life_task(job):
    i, settings = job
    _, p, src = R.context()
    (X, y), (Z, t) = stack(R.r0.gen_pool(TUNE + 1000 + i, 400, p, src, False)), stack(R.r0.gen_pool(TUNE + 7000 + i, 200, p, src, False))
    out = []
    for s in settings:
        m = HistGradientBoostingRegressor(random_state=i, **s).fit(X, y)
        e = np.maximum(m.predict(Z), 0.0) - t
        out.append([float(np.sqrt(np.mean(e ** 2))), float(np.sqrt(np.mean(e[t <= 20] ** 2)))])
    return out


def floor_task(ty):
    """Sum of squares around the best prediction from type, wear, and a visible overstrain condition; 200,000 episodes in all."""
    _, p, src = R.context()
    rng, n = np.random.default_rng([2709, ty]), int(round(200000 * p["type_probs"][ty]))
    inc, thr = R.r0.INC_BY_TYPE[ty], R.r0.OSF_THR[ty]
    m = int(np.ceil(R.r0.TWF_HI / inc)) + 1
    w = inc * np.arange(1, m + 1)
    sq = cycles = 0.0
    for part in np.array_split(np.arange(n), max(1, n // 20000)):
        k = len(part)
        tq = src["tq"][rng.integers(0, len(src["tq"]), (k, m))]
        osf = w * tq > thr
        end = np.argmax((w >= rng.uniform(R.r0.TWF_LO, R.r0.TWF_HI, k)[:, None]) | osf, axis=1)
        if part[0] == 0:
            rem_n, rem_s, rem_q = np.zeros(m), np.zeros(m), np.zeros(m)
        rem = end[:, None] - np.arange(m)
        alive = (rem >= 0) & ~((rem == 0) & osf)
        rem_n += alive.sum(0)
        rem_s += (rem * alive).sum(0)
        rem_q += (rem.astype(float) ** 2 * alive).sum(0)
        cycles += float((end + 1).sum())
    ok = rem_n > 0
    sq = float((rem_q[ok] - rem_s[ok] ** 2 / rem_n[ok]).sum())
    return sq, cycles, n


def labels(target):
    df = R.context()[0]
    y = df["Machine failure"].to_numpy(int) if target == "any" else ((df["TWF"] == 1) | (df["OSF"] == 1)).to_numpy(int)
    return df[R.r0.FEATS].to_numpy(), y, df[MODES].to_numpy(int)


def forest_task(job):
    target, leaf, feat, weight, split = job
    X, y, modes = labels(target)
    a, b = next(StratifiedShuffleSplit(1, test_size=0.2, random_state=split).split(X, y))
    q = RandomForestClassifier(n_estimators=100, min_samples_leaf=leaf, max_features=feat, class_weight=weight, n_jobs=1, random_state=split).fit(X[a], y[a]).predict_proba(X[b])[:, 1]
    out = {"ap": float(average_precision_score(y[b], q)), "auroc": float(roc_auc_score(y[b], q)), "positives": int(y[b].sum())}
    if leaf == 2 and feat == "sqrt" and weight == "balanced":
        for c in np.arange(1, 10) / 10:
            hit = q >= c
            tp = int((hit & (y[b] == 1)).sum())
            out[f"{c:.1f}"] = [tp, int(hit.sum()), int(y[b].sum())]
        out["mode_recall"] = {m: [int(((q >= 0.5) & (modes[b][:, i] == 1)).sum()), int(modes[b][:, i].sum())] for i, m in enumerate(MODES)}
    return out


def history(eps, life):
    """Preterminal cycles with a predicted life of at most 40 and the target 'the episode ends by TWF or OSF'."""
    X = np.vstack([e["X"] for e in eps])
    pre = np.concatenate([np.arange(e["T"]) < e["T"] - 1 for e in eps])
    z = np.concatenate([np.full(e["T"], e["fail_mode"] in ("TWF", "OSF")) for e in eps])
    q = pre & (np.maximum(life.predict(X), 0.0) <= 40)
    return X[q], z[q].astype(int)


def forecast_task(job):
    i, setting = job
    _, p, src = R.context()
    life = HistGradientBoostingRegressor(random_state=i, **setting).fit(*stack(R.r0.gen_pool(TUNE + 1000 + i, 400, p, src, False)))
    (X, y), (Z, t) = history(R.r0.gen_pool(TUNE + 5000 + i, 400, p, src, True), life), history(R.r0.gen_pool(TUNE + 8000 + i, 200, p, src, True), life)
    out = {"prevalence": float(t.mean())}
    for leaf in (5, 20, 50, 100, 200):
        q = RandomForestClassifier(n_estimators=100, min_samples_leaf=leaf, n_jobs=1, random_state=i).fit(X, y).predict_proba(Z)[:, 1]
        out[str(leaf)] = [float(log_loss(t, np.clip(q, 1e-6, 1 - 1e-6))), float(roc_auc_score(t, q))]
    out["base_rate"] = float(log_loss(t, np.full(len(t), y.mean())))
    return out


def tune():
    f = RUN / "results/tuning.json"
    if f.is_file():
        raise SystemExit("tuning.json exists; it is written once")
    t0, S = time.perf_counter(), life_settings()
    with ProcessPoolExecutor(4) as ex:
        chunks = [(i, S[k:k + 9]) for i in range(5) for k in range(0, len(S), 9)]
        res = list(ex.map(life_task, chunks))
        table = np.array([[x for (i, _), part in zip(chunks, res) if i == j for x in part] for j in range(5)])      # pairs x settings x 2
        mean = table.mean(axis=0)
        win = int(np.argmin(mean[:, 0]))
        fl = list(ex.map(floor_task, range(3)))
        grid = [(leaf, feat, w) for leaf in (1, 2, 5, 10, 20) for feat in ("sqrt", None) for w in (None, "balanced")]
        jobs = [(tg, *g, sp) for tg in ("any", "wear") for g in grid for sp in range(5)]
        fr = dict(zip(jobs, ex.map(forest_task, jobs, chunksize=5)))
        fc = list(ex.map(forecast_task, [(i, S[win]) for i in range(5)]))
    out = {"life": {"settings": S, "rmse_mean": mean[:, 0].tolist(), "rmse_last20": mean[:, 1].tolist(), "rmse_pairs": table[:, :, 0].tolist(), "chosen": win,
                    "floor": float(np.sqrt(sum(a for a, _, _ in fl) / sum(b for _, b, _ in fl))), "floor_episodes": sum(c for _, _, c in fl)}, "forests": {}}
    for tg in ("any", "wear"):
        ap = {str(g): float(np.mean([fr[(tg, *g, sp)]["ap"] for sp in range(5)])) for g in grid}
        g = max(grid, key=lambda x: ap[str(x)])
        v1 = [fr[(tg, 2, "sqrt", "balanced", sp)] for sp in range(5)]
        th = {}
        for c in [f"{x / 10:.1f}" for x in range(1, 10)]:
            pr = [[x[c][0] / x[c][1] if x[c][1] else 0.0, x[c][0] / x[c][2]] for x in v1]
            f1 = [2 * a * b / (a + b) if a + b else 0.0 for a, b in pr]
            th[c] = {"precision": float(np.mean([a for a, _ in pr])), "recall": float(np.mean([b for _, b in pr])), "f1": float(np.mean(f1))}
        out["forests"][tg] = {"ap": ap, "chosen": list(g), "chosen_ap": ap[str(g)], "v1_setting": {"ap": float(np.mean([x["ap"] for x in v1])), "auroc": float(np.mean([x["auroc"] for x in v1])), "thresholds": th,
                              "test_positives": float(np.mean([x["positives"] for x in v1])),
                              "mode_recall": {m: [sum(x["mode_recall"][m][0] for x in v1), sum(x["mode_recall"][m][1] for x in v1)] for m in MODES}}}
    ll = {leaf: float(np.mean([x[leaf][0] for x in fc])) for leaf in ("5", "20", "50", "100", "200")}
    leaf = min(ll, key=ll.get)
    out["forecast"] = {"log_loss": ll, "auroc": {k: float(np.mean([x[k][1] for x in fc])) for k in ll}, "base_rate_log_loss": float(np.mean([x["base_rate"] for x in fc])),
                       "prevalence": float(np.mean([x["prevalence"] for x in fc])), "chosen_leaf": int(leaf)}
    out["seconds"] = time.perf_counter() - t0
    f.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("life", out["life"]["rmse_mean"][0], "->", mean[win, 0], "floor", out["life"]["floor"], "|", S[win])
    for tg in ("any", "wear"):
        x = out["forests"][tg]
        print(tg, "AP", round(x["v1_setting"]["ap"], 3), "->", round(x["chosen_ap"], 3), x["chosen"])
    print("forecast", out["forecast"], f"{out['seconds']:.0f}s")


# ---------------------------------------------------------------- one replicate of N10

def forest(X, y, seed, leaf, feat, weight):
    return RandomForestClassifier(n_estimators=100, min_samples_leaf=leaf, max_features=feat, class_weight=weight, n_jobs=1, random_state=seed).fit(X, y)


def replicate(r, smoke=False):
    t0, T = time.perf_counter(), json.loads((RUN / "results/tuning.json").read_text(encoding="utf-8"))
    o = (lambda k: BASE + 9000 + k // 10 + r) if smoke else (lambda k: BASE + k + r)
    _, p, src = R.context()
    life = HistGradientBoostingRegressor(random_state=r, **T["life"]["settings"][T["life"]["chosen"]]).fit(*stack(R.r0.gen_pool(o(1000), 400, p, src, False)))
    (Xa, ya, _), (_, yw, _) = labels("any"), labels("wear")
    Xh, yh = history(R.r0.gen_pool(o(5000), 400, p, src, True), life)
    any_t, wear_t = T["forests"]["any"]["chosen"], T["forests"]["wear"]["chosen"]
    sets = {"any_v1": [forest(Xa, ya, BASE + 4000 + 3 * r + g, 2, "sqrt", "balanced") for g in range(3)],
            "any_tuned": [forest(Xa, ya, BASE + 40000 + 3 * r + g, *any_t) for g in range(3)],
            "wear_labels": [forest(Xa, yw, BASE + 50000 + 3 * r + g, *wear_t) for g in range(3)],
            "cause_forecast": [forest(Xh, yh, BASE + 60000 + 3 * r + g, T["forecast"]["chosen_leaf"], "sqrt", None) for g in range(3)]}
    pools = [R.pool_from_eps(R.r0.gen_pool(o(k), n, p, src, True)) for k, n in ((2000, 300), (3000, 400))]
    out = {"replicate": r, "rate": {}, "actions": {}, "setting": {}}
    hh, rank = np.tile(H, 31), np.repeat(R.CFG_RANK, 10)
    for name, trees in sets.items():
        C, prob = [], []
        for i, pl in enumerate(pools):
            rul, cand, masks = fast_shap.compute_masks(pl.X, life, trees, R.r0.CONFIGS, 40)
            C.append(R.Candidates(pl, rul, cand, masks, None, C[0].cuts if i else None))
            ok = pl.pre[cand]
            prob.append((cand[ok], rul[cand][ok], np.mean([f.predict_proba(pl.X[cand[ok]])[:, 1] for f in trees], axis=0)))
        V, E = C
        sf, ef = score(V.pool, V.fine), score(E.pool, E.fine)
        ug = np.searchsorted(R.H_FINE, H)

        def put(key, ri, rows, i):
            s = score(E.pool, rows[i])
            out["rate"][key], out["actions"][key] = float(s["rate"][0, ri]), float(s["n_p"][0])

        # fifth family and its wear gate: nine deciles among the validation candidate cycles at every threshold
        dec = np.arange(1, 10) / 10
        cut = np.stack([np.quantile(prob[0][2][prob[0][1] <= h], dec) if np.any(prob[0][1] <= h) else np.full(9, np.inf) for h in H], axis=1)
        wcut = np.stack([np.quantile(V.pool.wear[prob[0][0][prob[0][1] <= h]], dec) if np.any(prob[0][1] <= h) else np.full(9, np.inf) for h in H], axis=1)
        direct = [np.stack([R.first_action(pl, c[(q <= h) & (v >= cut[j, hi])]) for j in range(9) for hi, h in enumerate(H)]) for pl, (c, q, v) in zip(pools, prob)]
        dwear = [np.stack([R.first_action(pl, c[(q <= h) & (pl.wear[c] >= wcut[j, hi])]) for j in range(9) for hi, h in enumerate(H)]) for pl, (c, q, v) in zip(pools, prob)]
        for ri, ratio in enumerate(RATIOS):
            if name == "any_v1":
                put(f"{ratio}|ungated", ri, E.fine, ug[R.pick(sf["rate"][ug, ri], sf["b15"][ug], H)])
                put(f"{ratio}|fine", ri, E.fine, R.pick(sf["rate"][:, ri], sf["b15"], R.H_FINE))
            for f, fam in enumerate(FAMS):
                if f < 4:
                    sel = np.flatnonzero(np.repeat(R.CFG_FAM == f, 10))
                    gv, ge = V.gate.reshape(310, -1)[sel], E.gate.reshape(310, -1)[sel]
                    keys = (hh[sel], rank[sel])
                    wv, we = V.wear[f].reshape(-1, V.pool.E), E.wear[f].reshape(-1, E.pool.E)
                else:
                    gv, ge, keys, wv, we = direct[0], direct[1], (np.tile(H, 9), np.repeat(np.arange(9), 10)), dwear[0], dwear[1]
                s = score(V.pool, gv)
                b = R.pick(s["rate"][:, ri], s["b15"], *keys)
                put(f"{ratio}|{name}|{fam}|gate", ri, ge, b)
                out["setting"][f"{ratio}|{name}|{fam}"] = [int(keys[0][b]), int(sel[b] // 10) if f < 4 else int(b // 10)]
                put(f"{ratio}|{name}|{fam}|matched", ri, E.fine, R.pick(np.abs(sf["n_p"] - s["n_p"][b]), sf["rate"][:, ri], R.H_FINE))
                s = score(V.pool, wv)
                n = len(wv) // 10
                put(f"{ratio}|{name}|{fam}|wear", ri, we, R.pick(s["rate"][:, ri], s["b15"], np.tile(H, n), np.repeat(np.arange(n), 10)))
    out["seconds"] = time.perf_counter() - t0
    return out


def summary():
    rows = [json.loads(f.read_text(encoding="utf-8")) for f in sorted((RUN / "raw/improved_v2").glob("rep_*.json"))]
    first = [x for x in rows if x["replicate"] < 100]
    out = {"replicates": len(first), "cells": {}}

    def pct(q, c, g, boot):
        c, g = (np.array([x["rate"][k] for x in q]) for k in (c, g))
        v = 100 * (c - g) / c
        return {"mean": float(v.mean()), "ci": np.percentile(v[boot].mean(1), [2.5, 97.5]).tolist(), "better": int((v > 0).sum())}

    def cells(q):
        boot = np.random.default_rng(271001).integers(0, len(q), (10000, len(q)))
        return {f"{r}|{s}|{f}": {"matched": pct(q, f"{r}|{s}|{f}|matched", f"{r}|{s}|{f}|gate", boot), "wear": pct(q, f"{r}|{s}|{f}|wear", f"{r}|{s}|{f}|gate", boot),
                                 "ungated": pct(q, f"{r}|ungated", f"{r}|{s}|{f}|gate", boot), "actions": float(np.mean([x["actions"][f"{r}|{s}|{f}|gate"] for x in q]))}
                for r in RATIOS for s in SETS for f in FAMS}
    out["cells"] = cells(first)
    both = [k for k, v in out["cells"].items() if v["matched"]["mean"] > 0 and v["wear"]["mean"] > 0]
    sure = [k for k, v in out["cells"].items() if v["matched"]["ci"][0] > 0 and v["wear"]["ci"][0] > 0]
    out["cheaper_than_both"], out["intervals_above_zero"] = both, sure
    second = [x for x in rows if x["replicate"] >= 100]
    if second:
        out["repetition"] = {"replicates": len(second), "cells": {k: v for k, v in cells(second).items() if k in sure}}
    (RUN / "results/improved_v2.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    for k, v in out["cells"].items():
        print(f"{k:34s} matched {v['matched']['mean']:+.2f} [{v['matched']['ci'][0]:+.2f},{v['matched']['ci'][1]:+.2f}]  wear {v['wear']['mean']:+.2f} [{v['wear']['ci'][0]:+.2f},{v['wear']['ci'][1]:+.2f}]"
              f"  ungated {v['ungated']['mean']:+.2f}  actions {v['actions']:.0f}")
    print("cheaper than both:", both, "| both intervals above zero:", sure)


if __name__ == "__main__":
    cmd = sys.argv[1]
    (RUN / "results").mkdir(parents=True, exist_ok=True)
    if cmd == "tune":
        tune()
    elif cmd == "smoke":
        x = replicate(0, smoke=True)
        print(f"{x['seconds']:.0f}s", len(x["rate"]), "cost rates")
    elif cmd == "summary":
        summary()
    else:
        d = RUN / "raw/improved_v2"
        d.mkdir(parents=True, exist_ok=True)
        for r in range(int(sys.argv[2]), int(sys.argv[3])):
            f = d / f"rep_{r:03d}.json"
            if f.is_file():
                continue
            x = replicate(r)
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(x) + "\n", encoding="utf-8")
            os.replace(tmp, f)
            print(r, f"{x['seconds']:.0f}s", flush=True)
