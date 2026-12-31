#!/usr/bin/env python3
"""Nested replicates: protocol items A1 (replay inside A2), A2, A3 and the stored inputs of A4, A5, B2, B3, C and G1.

One process, one checkpoint per replicate. The simulator and the 31 gate configurations come from the unchanged r0 module; the
attribution masks use fast_shap.py, which reproduces the stored r0 masks bit by bit; accounting, selection and controls are written here. `check-r0` compares this accounting and the
r0 selection rule with the stored r0 rows before anything new is computed.
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import csv
import ctypes
import hashlib
import importlib.util
import json
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import scipy
import sklearn
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[1]
E5 = ROOT / "experiments/tool_shared_pools"
COR = ROOT / "experiments/tool_shared_pools_rescored"
PROTOCOL = ROOT / "plans/1_mode_aware_plan_and_seeded_faults.md"
LOCK_TOOL = None                                    # the local lock check is not part of the archive
CHANGE_ID = "MCL-F08-20261228-023"

sys.path.insert(0, str(Path(__file__).resolve().parent))
_spec = importlib.util.spec_from_file_location("r0_e5", E5 / "src/run_e5.py")
r0 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(r0)

import fast_shap  # noqa: E402

BASE = 2612280000
RATIOS = np.array([5.0, 10.0, 20.0])
RATIO_UNIT = np.array([110, 210, 410])               # 20 x (corrective cost + downtime cost) per failure
H_SEL = np.array(r0.H_SELECT)                       # ten r0 thresholds
H_FINE = np.arange(-1, 61)                          # -1 is "never act"
FAMILIES = list(r0.FAMILIES)
CFG_ID = [c["id"] for c in r0.CONFIGS]
CFG_FAM = np.array([FAMILIES.index(c["family"]) for c in r0.CONFIGS])
K_FAM = np.array([int((CFG_FAM == f).sum()) for f in range(4)])
CFG_RANK = np.argsort(np.argsort(CFG_ID))
MODES = ["TWF", "OSF", "HDF", "PWF", "RNF"]
CELLS = [(1.0, 0.0, 0)] + [(a, b, 0) for a in (1.0, 0.75, 0.5) for b in (0.0, 0.1, 0.25) if (a, b) != (1.0, 0.0)] \
    + [(1.0, 0.0, 2), (1.0, 0.0, 5)]
ARMS = ["ungated", "fine", "gate", "matched", "wear", "permuted", "ungated_origsel", "gate_origsel", "ungated_corrsel", "gate_corrsel"]
N_REC = len(CELLS) * 3 * 18 + 2 * 3 * 5
PLAN = {0: 200, 1: 30, 2: 30}
TARGET = {1: 0.386, 2: 0.50}
assert K_FAM.tolist() == [1, 6, 9, 15] and len(CELLS) == 11


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def log(msg):
    line = f"{datetime.now().astimezone().isoformat()} {msg}"
    print(line, flush=True)
    (RUN / "logs").mkdir(parents=True, exist_ok=True)
    with open(RUN / "logs/run.log", "a", encoding="utf-8", newline="\n") as f:
        f.write(line + "\n")


# ---------------------------------------------------------------- pools

class Pool:
    def __init__(self, X, T, mode, wtwf):
        self.X, self.T = X, np.asarray(T, dtype=np.int64)
        self.mode, self.wtwf = np.asarray(mode, dtype=np.int64), np.asarray(wtwf, dtype=float)
        self.E = len(self.T)
        self.start = np.concatenate([[0], np.cumsum(self.T)[:-1]])
        self.eid = np.repeat(np.arange(self.E), self.T)
        self.t = np.arange(len(X)) - self.start[self.eid]
        self.pre = self.t < self.T[self.eid] - 1
        self.wear = X[:, 5]
        self.inc = r0.INC_BY_TYPE[X[self.start, 0].astype(int)]
        self.aff = self.mode < 2
        assert len(X) == self.T.sum()


def pool_from_eps(eps):
    return Pool(np.vstack([e["X"] for e in eps]), [e["T"] for e in eps],
                [MODES.index(e["fail_mode"]) for e in eps], [e["w_twf"] for e in eps])


def pool_from_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return Pool(z["X"].astype(float), z["Ts"], [MODES.index(m) for m in z["modes"].astype(str)], z["wtwf"])


def gen_path(rng, urng, p, src):
    """Degradation path with recorded potential shocks; one retention draw per cycle (scenarios 1 and 2)."""
    ty = int(rng.choice(3, p=p["type_probs"]))
    inc, w_twf = float(r0.INC_BY_TYPE[ty]), float(rng.uniform(r0.TWF_LO, r0.TWF_HI))
    air, wear, n, c = p["air_mu"] + rng.normal(0, p["air_sd_stat"]), 0.0, len(src["tq"]), 2 * np.pi / 60.0
    rows, shock = [], []
    for _ in range(r0.MAX_CYCLES_WATCHDOG):
        air = p["air_mu"] + p["air_rho"] * (air - p["air_mu"]) + rng.normal(0, p["air_sig"])
        j, u_rnf = int(rng.integers(n)), rng.random()
        d_t, tq, rpm = float(src["dT"][j]), float(src["tq"][j]), float(src["rpm"][j])
        wear += inc
        rows.append((ty, air, air + d_t, rpm, tq, wear))
        if wear >= w_twf:
            end = "TWF"
        elif wear * tq > r0.OSF_THR[ty]:
            end = "OSF"
        else:
            power = tq * rpm * c
            shock.append("HDF" if d_t < 8.6 and rpm < 1380 else "PWF" if power < 3500 or power > 9000 else "RNF" if u_rnf < 0.001 else "")
            continue
        shock.append("")
        return {"X": np.asarray(rows, dtype=float), "end": end, "shock": np.array(shock), "u": urng.random(len(rows)), "w_twf": w_twf}
    raise RuntimeError("watchdog reached")


def cut_path(ep, q):
    hit = np.flatnonzero((ep["shock"] != "") & (ep["u"] < q))
    T = int(hit[0]) + 1 if len(hit) else len(ep["X"])
    return {"X": ep["X"][:T], "T": T, "fail_mode": str(ep["shock"][T - 1]) if len(hit) else ep["end"], "w_twf": ep["w_twf"]}


def gen_paths(seed, n, p, src):
    rng = np.random.default_rng(seed)
    return [gen_path(rng, np.random.default_rng([seed, e, 77]), p, src) for e in range(n)]


# ---------------------------------------------------------------- policies and accounting

def first_action(pool, idx):
    """First permitted preterminal cycle per episode; -1 when the policy never acts."""
    out = np.full(pool.E, -1, dtype=np.int64)
    if len(idx):
        e = pool.eid[idx]
        new = np.concatenate([[True], e[1:] != e[:-1]])
        out[e[new]] = pool.t[idx[new]]
    return out


def score(pool, A, cell=CELLS[0]):
    """Corrected accounting in expectation for first-action rows A (P x E)."""
    qt, qn, delta = cell
    A = np.atleast_2d(A)
    act, lead = A >= 0, pool.T - 1 - A
    prob = np.where(pool.aff, np.where(lead >= delta, qt, 0.0), qn)
    p20 = np.rint(20.0 * prob).astype(np.int64) * act                 # prevention probability in twentieths
    if np.any(p20[(prob == 0.0) & act] != 0):
        raise RuntimeError("credited prevention with zero probability")
    n_p, nf20 = act.sum(1), 20 * pool.E - p20.sum(1)
    den = (p20 * (A + 1) + (20 - p20) * pool.T).sum(1)                # 20 x operating cycles
    num = 440 * n_p[:, None] + nf20[:, None] * RATIO_UNIT             # 400 x cost
    late = (np.maximum(lead - 15, 0) * act).sum(1)
    return {"rate": num / (20 * den)[:, None], "b15": (20 * late) / den, "n_p": n_p.astype(float), "n_f": nf20 / 20.0, "op": den / 20.0}


def score_original(pool, A):
    """The withdrawn r0 evaluator: every action is credited, whatever the terminal mode."""
    A = np.atleast_2d(A)
    act = A >= 0
    n_p, n_f = act.sum(1), (~act).sum(1)
    op = np.where(act, A + 1, pool.T).sum(1)
    wear_at = np.where(act, pool.wear[pool.start + np.maximum(A, 0)], 0.0)
    rem = np.where(act, (pool.wtwf - wear_at) / pool.inc, 0.0)
    rate = (22 * n_p[:, None] + n_f[:, None] * RATIO_UNIT) / (20 * op)[:, None]
    return {"rate": rate, "x15": (np.maximum(rem - 15.0, 0.0) * act).sum(1) / op, "n_p": n_p, "n_f": n_f}


def pick(rate, *keys):
    return int(np.lexsort(tuple(reversed((rate,) + keys)))[0])


class Candidates:
    """All first-action rows of one pool; `cuts` (from validation) defines the raw-wear gates."""

    def __init__(self, pool, rul, cand, masks, perm_rng=None, cuts=None):
        self.pool = pool
        near = np.flatnonzero(pool.pre & (rul <= 60))
        self.fine = np.vstack([first_action(pool, near[rul[near] <= h]) if h >= 0 else np.full(pool.E, -1) for h in H_FINE])
        ok = pool.pre[cand]
        c, m, r = cand[ok], masks[:, ok], rul[cand][ok]
        self.gate = np.stack([[first_action(pool, c[m[i] & (r <= h)]) for h in H_SEL] for i in range(len(CFG_ID))])
        self.cuts = cuts if cuts is not None else self._cuts(c, r)
        w = pool.wear[c]
        self.wear = [np.stack([[first_action(pool, c[(r <= h) & (w >= self.cuts[f][j, hi])]) for hi, h in enumerate(H_SEL)]
                               for j in range(K_FAM[f])]) for f in range(4)]
        self.pass_rate = m.mean(1) if m.shape[1] else np.full(len(CFG_ID), np.nan)
        self.store = {"near": near.astype(np.int32), "near_rul": rul[near], "near_wear": pool.wear[near].astype(np.float32),
                      "cand": c.astype(np.int32), "masks": np.packbits(m, axis=0)}
        if perm_rng is not None:
            stratum, order = np.searchsorted(H_SEL, r, side="left"), np.arange(len(c))
            for s in range(len(H_SEL)):
                loc = np.flatnonzero(stratum == s)
                order[loc] = loc[perm_rng.permutation(len(loc))]
            if np.array_equal(order, np.arange(len(c))):
                raise RuntimeError("permutation is the identity")
            pm = m[:, order]
            self.perm = np.stack([[first_action(pool, c[pm[i] & (r <= h)]) for h in H_SEL] for i in range(len(CFG_ID))])
            self.store["perm_order"] = order.astype(np.int32)

    def _cuts(self, c, r):
        w, out = self.pool.wear[c], []
        for f in range(4):
            q = np.arange(1, K_FAM[f] + 1) / (K_FAM[f] + 1)
            out.append(np.stack([np.quantile(w[r <= h], q) if np.any(r <= h) else np.full(K_FAM[f], np.inf) for h in H_SEL], axis=1))
        return out


def distinct(a):
    return int(len(np.unique(a.reshape(-1, a.shape[-1]), axis=0)))


def select_all(val, ev):
    """Selections on `val`, first actions of the same policies on `ev`."""
    recs, a_ev, a_val = [], [], []
    ug = np.searchsorted(H_FINE, H_SEL)
    hh = np.tile(H_SEL, (len(CFG_ID), 1))
    rank = np.tile(CFG_RANK[:, None], (1, len(H_SEL)))

    def add(cell, ri, arm, fam, cfg, h, j, cut, av, ae):
        recs.append((cell, int(RATIOS[ri]), ARMS.index(arm), fam, cfg, h, j, cut))
        a_val.append(av)
        a_ev.append(ae)

    for ci, cell in enumerate(CELLS):
        sf = score(val.pool, val.fine, cell)
        sg = score(val.pool, val.gate.reshape(-1, val.pool.E), cell)
        sp = score(val.pool, val.perm.reshape(-1, val.pool.E), cell)
        sw = [score(val.pool, w.reshape(-1, val.pool.E), cell) for w in val.wear]
        for ri in range(3):
            k = ug[pick(sf["rate"][ug, ri], sf["b15"][ug], H_SEL)]
            add(ci, ri, "ungated", -1, -1, int(H_FINE[k]), -1, np.nan, val.fine[k], ev.fine[k])
            k = pick(sf["rate"][:, ri], sf["b15"], H_FINE)
            add(ci, ri, "fine", -1, -1, int(H_FINE[k]), -1, np.nan, val.fine[k], ev.fine[k])
            for f in range(4):
                sel = np.flatnonzero(np.repeat(CFG_FAM == f, len(H_SEL)))
                for arm, s, src_v, src_e in (("gate", sg, val.gate, ev.gate), ("permuted", sp, val.perm, ev.perm)):
                    b = sel[pick(s["rate"][sel, ri], s["b15"][sel], hh.ravel()[sel], rank.ravel()[sel])]
                    i, hi = divmod(int(b), len(H_SEL))
                    add(ci, ri, arm, f, i, int(H_SEL[hi]), -1, np.nan, src_v[i, hi], src_e[i, hi])
                    if arm == "gate":
                        gap = np.abs(sf["n_p"] - s["n_p"][b])
                        k = pick(gap, sf["rate"][:, ri], H_FINE)
                        add(ci, ri, "matched", f, -1, int(H_FINE[k]), -1, np.nan, val.fine[k], ev.fine[k])
                jj, hw = np.meshgrid(np.arange(K_FAM[f]), H_SEL, indexing="ij")
                b = pick(sw[f]["rate"][:, ri], sw[f]["b15"], hw.ravel(), jj.ravel())
                j, hi = divmod(b, len(H_SEL))
                add(ci, ri, "wear", f, -1, int(H_SEL[hi]), j, float(val.cuts[f][j, hi]), val.wear[f][j, hi], ev.wear[f][j, hi])
    flat = val.gate.reshape(-1, val.pool.E)
    so, sgo = score_original(val.pool, val.fine[ug]), score_original(val.pool, flat)
    sc, sgc = score(val.pool, val.fine[ug]), score(val.pool, flat)
    for tag, u, g in (("origsel", so, sgo), ("corrsel", sc, sgc)):     # only the cost accounting differs
        for ri in range(3):
            k = ug[pick(u["rate"][:, ri], H_SEL)]
            add(0, ri, f"ungated_{tag}", -1, -1, int(H_FINE[k]), -1, np.nan, val.fine[k], ev.fine[k])
            for f in range(4):
                sel = np.flatnonzero(np.repeat(CFG_FAM == f, len(H_SEL)))
                b = sel[pick(g["rate"][sel, ri], sgo["x15"][sel], hh.ravel()[sel], rank.ravel()[sel])]
                i, hi = divmod(int(b), len(H_SEL))
                add(0, ri, f"gate_{tag}", f, i, int(H_SEL[hi]), -1, np.nan, val.gate[i, hi], ev.gate[i, hi])
    return recs, np.vstack(a_val), np.vstack(a_ev)


# ---------------------------------------------------------------- one replicate

def replicate(s, r, q, ctx, smoke=False):
    b = BASE + 10000 * s
    o = (lambda k: b + 9000 + k // 10 + r) if smoke else (lambda k: b + k + r)
    df, p, src = ctx
    t0 = time.perf_counter()
    tr = r0.gen_pool(o(1000), 400, p, src, False)
    te = r0.gen_pool(o(7000), 200, p, src, False)
    model = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.08, random_state=9000 + r if smoke else r)
    model.fit(np.vstack([e["X"] for e in tr]), np.concatenate([e["rul"] for e in tr]))
    pred = np.maximum(model.predict(np.vstack([e["X"] for e in te])), 0.0)
    err = pred - np.concatenate([e["rul"] for e in te])
    Xa, ya = df[r0.FEATS].to_numpy(), df["Machine failure"].to_numpy(int)
    seed0 = b + 9900 + 3 * r if smoke else b + 4000 + 3 * r
    gates = [RandomForestClassifier(n_estimators=100, min_samples_leaf=2, class_weight="balanced", n_jobs=1, random_state=seed0 + g).fit(Xa, ya)
             for g in range(3)]
    t1 = time.perf_counter()

    def pool(seed, n):
        return pool_from_eps(r0.gen_pool(seed, n, p, src, True) if s == 0 else [cut_path(e, q) for e in gen_paths(seed, n, p, src)])

    cands = []
    vp, ep = pool(o(2000), 300), pool(o(3000), 400)
    for i, pl in enumerate((vp, ep)):
        rul, cand, masks = fast_shap.compute_masks(pl.X, model, gates, r0.CONFIGS, max(r0.H_SELECT))
        cands.append(Candidates(pl, rul, cand, masks, np.random.default_rng([o(6000), i]), cands[0].cuts if i else None))
    val, ev = cands
    recs, a_val, a_ev = select_all(val, ev)
    t2 = time.perf_counter()
    dis = []
    for f in range(4):
        for ri in range(3):
            g = next(x for x in recs if x[0] == 0 and x[1] == int(RATIOS[ri]) and x[2] == 2 and x[3] == f)
            hi = int(np.flatnonzero(H_SEL == g[5])[0])
            dis.append(float(np.mean(ev.perm[g[4], hi] != ev.gate[g[4], hi])))
    arrays = {"rec": np.array([x[:7] for x in recs], dtype=np.int32), "cut": np.array([x[7] for x in recs]),
              "act_val": a_val.astype(np.int16), "act_ev": a_ev.astype(np.int16),
              "T_val": vp.T.astype(np.int16), "mode_val": vp.mode.astype(np.int8), "T_ev": ep.T.astype(np.int16), "mode_ev": ep.mode.astype(np.int8),
              "wtwf_val": vp.wtwf, "inc_val": vp.inc, "wtwf_ev": ep.wtwf, "inc_ev": ep.inc, "pass_val": val.pass_rate, "pass_ev": ev.pass_rate,
              "rul_pred": pred.astype(np.float32), "rul_true": np.concatenate([e["rul"] for e in te]).astype(np.int16)}
    for tag, cd in (("val", val), ("ev", ev)):
        arrays.update({f"{tag}_{k}": v for k, v in cd.store.items()})
    info = {"scenario": s, "replicate": r, "q": q, "rul_rmse": float(np.sqrt(np.mean(err ** 2))), "rul_mae": float(np.mean(np.abs(err))),
            "wear_mean_ev": float(ep.wear.mean()), "wear_ks_ai4i": float(stats.ks_2samp(ep.wear, df["Tool wear [min]"].to_numpy(float)).statistic),
            "cycles_ev": int(len(ep.X)), "mode_counts_ev": np.bincount(ep.mode, minlength=5).tolist(),
            "mode_counts_val": np.bincount(vp.mode, minlength=5).tolist(), "perm_disagreement_same_setting": dis, "candidates_ev": int(len(ev.store["cand"])),
            "distinct": {"ungated": distinct(val.fine[np.searchsorted(H_FINE, H_SEL)]), "fine": distinct(val.fine),
                         "gate": [distinct(val.gate[CFG_FAM == f]) for f in range(4)], "permuted": [distinct(val.perm[CFG_FAM == f]) for f in range(4)],
                         "wear": [distinct(val.wear[f]) for f in range(4)]},
            "seconds": {"models": t1 - t0, "pools_masks_selection": t2 - t1}}
    return arrays, info


def context():
    df = r0.load_ai4i()
    return df, r0.base_params(df), r0.load_pools(df)


def calibrate(s, ctx):
    """Bisection of the shock-retention probability on ten calibration pools; reads terminal modes only."""
    path = RUN / f"decision/scenario_{s}.json"
    if path.is_file():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old["scenario"] != s or old["target_share"] != TARGET[s] or abs(old["share"] - TARGET[s]) > 0.01 or old["episodes"] != 6000:
            raise RuntimeError(f"calibration record of scenario {s} is not valid")
        return old["q"]
    target, b = TARGET[s], BASE + 10000 * s
    paths = [e for k in range(10) for e in gen_paths(b + 5000 + k, 600, ctx[1], ctx[2])]

    def share(q):
        return float(np.mean([cut_path(e, q)["fail_mode"] in ("TWF", "OSF") for e in paths]))

    lo, hi, trace = 0.0, 1.0, []
    for _ in range(20):
        q = (lo + hi) / 2
        v = share(q)
        trace.append([q, v])
        if abs(v - target) <= 0.001:
            break
        lo, hi = (q, hi) if v > target else (lo, q)
    assert abs(v - target) <= 0.01, trace
    eps = [cut_path(e, q) for e in paths]
    rec = {"scenario": s, "target_share": target, "q": q, "share": v, "trace": trace, "episodes": len(eps),
           "wear_mean": float(np.mean(np.concatenate([e["X"][:, 5] for e in eps]))),
           "mode_counts": {m: int(sum(e["fail_mode"] == m for e in eps)) for m in MODES}}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    log(f"calibration scenario={s} q={q:.5f} share={v:.4f}")
    return q


# ---------------------------------------------------------------- checks against r0

def slow_reference(pool, a, ratio):
    n_p = n_f = op = 0
    for e in range(pool.E):
        acted, aff = a[e] >= 0, MODES[pool.mode[e]] in ("TWF", "OSF")
        n_p += acted
        if acted and aff:
            op += int(a[e]) + 1
        else:
            n_f += 1
            op += int(pool.T[e])
    return (n_p * 1.0 + n_f * ratio + 0.05 * (2 * n_p + 10 * n_f)) / op


def check_r0():
    cfg = {c: i for i, c in enumerate(CFG_ID)}
    pools = {}
    for kind, seeds in (("validation", r0.VAL_SEEDS), ("evaluation", r0.EVAL_SEEDS)):
        for sd in seeds:
            pl = pool_from_npz(E5 / f"raw/pools/{kind}_{sd}.npz")
            with np.load(E5 / f"raw/masks/{kind}_{sd}.npz", allow_pickle=False) as z:
                assert z["config_ids"].astype(str).tolist() == CFG_ID
                pools[(kind, sd)] = Candidates(pl, z["rul"], z["cand"], z["masks"])
    ug = np.searchsorted(H_FINE, H_SEL)
    hh, rank = np.tile(H_SEL, (31, 1)).ravel(), np.tile(CFG_RANK[:, None], (1, 10)).ravel()
    bad = n = 0
    for row in csv.DictReader(open(E5 / "processed/family_selection_rows.csv", encoding="utf-8")):
        if row["ratio"] == "2":
            continue
        c, ri, f = pools[("validation", int(row["validation_seed"]))], [5, 10, 20].index(int(row["ratio"])), FAMILIES.index(row["family"])
        so, sg = score_original(c.pool, c.fine[ug]), score_original(c.pool, c.gate.reshape(-1, c.pool.E))
        sel = np.flatnonzero(np.repeat(CFG_FAM == f, 10))
        b = sel[pick(sg["rate"][sel, ri], sg["x15"][sel], hh[sel], rank[sel])]
        got = (CFG_ID[b // 10], int(H_SEL[b % 10]), int(H_SEL[pick(so["rate"][:, ri], H_SEL)]))
        bad += got != (row["config_id"], int(row["h"]), int(row["ungated_h"]))
        n += 1
    worst = 0.0
    m = 0
    for row in csv.DictReader(open(COR / "processed/mechanism_corrected_evaluation_rows.csv", encoding="utf-8")):
        if row["ratio"] == "2":
            continue
        c, ri = pools[("evaluation", int(row["evaluation_seed"]))], [5, 10, 20].index(int(row["ratio"]))
        acts = {"gate": c.gate[cfg[row["config_id"]], int(np.flatnonzero(H_SEL == int(row["h"]))[0])],
                "ungated": c.fine[int(row["ungated_h"]) + 1], "matched": c.fine[int(row["matched_h"]) + 1]}
        for arm, a in acts.items():
            s = score(c.pool, a)
            worst = max(worst, abs(s["rate"][0, ri] - float(row[f"{arm}_cost_rate"])), abs(s["n_p"][0] - float(row[f"{arm}_n_prev"])),
                        abs(s["b15"][0] - float(row[f"{arm}_excess15_per_op"])), abs(s["n_f"][0] - float(row[f"{arm}_n_fail"])))
            m += 1
            if m % 97 == 0:
                worst = max(worst, abs(slow_reference(c.pool, a, float(RATIOS[ri])) - s["rate"][0, ri]))
    log(f"check-r0 selection rows={n} mismatches={bad}; corrected scores={m} worst_abs_difference={worst:.3e}")
    if bad or worst > 1e-12:
        raise SystemExit("check-r0 FAILED")
    return {"selection_rows": n, "selection_mismatches": bad, "scores": m, "worst_abs_difference": worst}


def input_key():
    parts = [PROTOCOL, Path(__file__), Path(fast_shap.__file__), E5 / "src/run_e5.py", ROOT / "code/common.py", ROOT / "data/ai4i2020.csv"]
    return hashlib.sha256("".join(sha256(p) for p in parts).encode()).hexdigest()


def write_unit(s, r, arrays, info):
    info["input_key"] = input_key()
    d = RUN / f"raw/scenario_{s}"
    d.mkdir(parents=True, exist_ok=True)
    f, tmp = d / f"rep_{r:03d}.npz", d / f"rep_{r:03d}.tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, f)
    info["npz_sha256"] = sha256(f)
    j, tj = d / f"rep_{r:03d}.json", d / f"rep_{r:03d}.json.tmp"
    tj.write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    os.replace(tj, j)


def done(s, r):
    d = RUN / f"raw/scenario_{s}"
    j, f = d / f"rep_{r:03d}.json", d / f"rep_{r:03d}.npz"
    try:
        i = json.loads(j.read_text(encoding="utf-8"))
        q = 1.0 if s == 0 else calibrate(s, None)
        ok = i["npz_sha256"] == sha256(f) and i["input_key"] == input_key() and (i["scenario"], i["replicate"], i["q"]) == (s, r, q)
        with np.load(f, allow_pickle=False) as z:
            return ok and z["act_ev"].shape == (N_REC, 400) and z["act_val"].shape == (N_REC, 300) and len(z["rec"]) == N_REC
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["check-r0", "smoke", "run"])
    ap.add_argument("--plan", default="0:200,1:30,2:30")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if os.name == "nt":
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        assert k32.SetPriorityClass(k32.GetCurrentProcess(), 0x20)      # normal; below normal received 6% to 24% of one core on this host
    if a.phase == "check-r0":
        print(json.dumps(check_r0(), indent=1))
        return
    ctx = context()
    if a.phase == "smoke":
        for s, q in ((0, 1.0), (1, 0.5)):
            arrays, info = replicate(s, 0, q, ctx, smoke=True)
            size = sum(v.nbytes for v in arrays.values())
            print(json.dumps({"scenario": s, "seconds": info["seconds"], "records": len(arrays["rec"]), "raw_bytes": size,
                              "cycles_ev": info["cycles_ev"], "perm_disagreement_min": min(info["perm_disagreement_same_setting"]),
                              "distinct": info["distinct"]}))
        return
    env = {"started": datetime.now().astimezone().isoformat(), "host": platform.node(), "python": platform.python_version(), "numpy": np.__version__,
           "scipy": scipy.__version__, "sklearn": sklearn.__version__, "shap": r0.shap.__version__, "pid": os.getpid(), "argv": sys.argv,
           "protocol_sha256": sha256(PROTOCOL), "script_sha256": sha256(__file__), "fast_shap_sha256": sha256(fast_shap.__file__), "r0_module_sha256": sha256(E5 / "src/run_e5.py"),
           "ai4i_sha256": sha256(ROOT / "data/ai4i2020.csv"), "check_r0": check_r0()}
    (RUN / "logs").mkdir(parents=True, exist_ok=True)
    (RUN / f"logs/environment_{datetime.now():%Y%m%dT%H%M%S}.json").write_text(json.dumps(env, indent=1) + "\n", encoding="utf-8")
    (RUN / "manifest.json").write_text(json.dumps({"config_ids": CFG_ID, "families": FAMILIES, "config_family": CFG_FAM.tolist(), "h_select": H_SEL.tolist(),
        "h_fine": H_FINE.tolist(), "arms": ARMS, "cells": CELLS, "modes": MODES, "ratios": RATIOS.tolist(), "record_columns":
        ["cell", "ratio", "arm", "family", "config", "h", "wear_quantile"], "plan": PLAN, "input_key": input_key()}, indent=1) + "\n", encoding="utf-8")
    plan = [tuple(int(x) for x in part.split(":")) for part in a.plan.split(",")]
    if [p[0] for p in plan] != sorted({p[0] for p in plan}) or any(p[1] > PLAN[p[0]] for p in plan):
        raise SystemExit("plan is outside the locked inventory")
    n = 0
    for s, m in plan:
        q = 1.0 if s == 0 else calibrate(s, ctx)
        for r in range(m):
            if done(s, r):
                continue
            used = sum(sum(json.loads(x.read_text(encoding="utf-8"))["seconds"].values()) for x in RUN.glob("raw/scenario_*/rep_*.json"))
            size = sum(x.stat().st_size for x in RUN.glob("raw/scenario_*/rep_*.npz"))
            if used > 12 * 3600 or size > 2 * 1024 ** 3:
                raise SystemExit(f"resource ceiling reached: {used:.0f} s, {size} bytes")
            t = time.perf_counter()
            write_unit(s, r, *replicate(s, r, q, ctx))
            n += 1
            log(f"unit_complete scenario={s} replicate={r} seconds={time.perf_counter() - t:.1f}")
            if a.limit and n >= a.limit:
                return
    log("plan_complete")


if __name__ == "__main__":
    main()
