"""Exact path-dependent TreeSHAP for few features (here six), class-1 output of a scikit-learn random forest.

For one leaf the Shapley contribution depends only on which path features admit the row (a bit pattern) and on the cover
ratios along the path. All patterns of a leaf are tabulated once, and every row adds one table entry per leaf. The result is
the value `shap.TreeExplainer(forest).shap_values(x)[..., 1]` returns, up to floating-point rounding; `verify` compares
the 31 gate masks built from it with the stored r0 masks.
"""
import math

import numpy as np
from numba import njit

W = np.zeros((8, 8))
for _d in range(1, 8):
    for _s in range(_d):
        W[_d, _s] = math.factorial(_s) * math.factorial(_d - _s - 1) / math.factorial(_d)


@njit(cache=True, fastmath=False)
def _forest(x, left, right, feat, thr, cover, val, starts, W, phi):
    n, m = x.shape
    lo, hi, z = np.empty((64, m)), np.empty((64, m)), np.empty((64, m))
    used = np.empty((64, m), dtype=np.int64)
    stack = np.empty(64, dtype=np.int64)
    uf = np.empty(m, dtype=np.int64)
    table, coef = np.empty((1 << m, m)), np.zeros(m + 1)
    for t in range(len(starts) - 1):
        o, top = starts[t], 0
        stack[0] = o
        for j in range(m):
            lo[0, j], hi[0, j], z[0, j], used[0, j] = -np.inf, np.inf, 1.0, 0
        while top >= 0:
            k = stack[top]
            if left[k] >= 0:
                f, c = feat[k], thr[k]
                a, b = o + left[k], o + right[k]
                for j in range(m):
                    lo[top + 1, j], hi[top + 1, j], z[top + 1, j], used[top + 1, j] = lo[top, j], hi[top, j], z[top, j], used[top, j]
                # left child on top of the stack, right child below it
                if c < hi[top + 1, f]:
                    hi[top + 1, f] = c
                z[top + 1, f] *= cover[a] / cover[k]
                used[top + 1, f] = 1
                stack[top + 1] = a
                if c > lo[top, f]:
                    lo[top, f] = c
                z[top, f] *= cover[b] / cover[k]
                used[top, f] = 1
                stack[top] = b
                top += 1
                continue
            d = 0
            for j in range(m):
                if used[top, j]:
                    uf[d] = j
                    d += 1
            v = val[k]
            if d > 0 and v != 0.0:
                full = 1 << d
                for pat in range(full):
                    for i in range(d):
                        # coefficients by coalition size of prod_q (z_q + o_q t) over the other path features
                        coef[0], deg = 1.0, 0
                        for q in range(d):
                            if q == i:
                                continue
                            zq, oq = z[top, uf[q]], (pat >> q) & 1
                            coef[deg + 1] = coef[deg] if oq else 0.0
                            for s in range(deg, 0, -1):
                                coef[s] = coef[s] * zq + (coef[s - 1] if oq else 0.0)
                            coef[0] *= zq
                            deg += 1
                        acc = 0.0
                        for s in range(d):
                            acc += W[d, s] * coef[s]
                        table[pat, i] = v * (((pat >> i) & 1) - z[top, uf[i]]) * acc
                for r in range(n):
                    pat = 0
                    for i in range(d):
                        w = x[r, uf[i]]
                        if w > lo[top, uf[i]] and w <= hi[top, uf[i]]:
                            pat |= 1 << i
                    for i in range(d):
                        phi[r, uf[i]] += table[pat, i]
            top -= 1


def pack(forest):
    L, R, F, T, C, V, S = [], [], [], [], [], [], [0]
    for est in forest.estimators_:
        t = est.tree_
        L.append(t.children_left)
        R.append(t.children_right)
        F.append(t.feature)
        T.append(t.threshold)
        C.append(t.weighted_n_node_samples)
        v = t.value[:, 0, :]
        V.append(v[:, 1] / v.sum(axis=1) / len(forest.estimators_))
        S.append(S[-1] + t.node_count)
    return (np.concatenate(L).astype(np.int64), np.concatenate(R).astype(np.int64), np.concatenate(F).astype(np.int64),
            np.concatenate(T).astype(np.float64), np.concatenate(C).astype(np.float64), np.concatenate(V), np.array(S, dtype=np.int64))


def shap_class1(forest, x):
    x32 = np.asarray(x, dtype=np.float32).astype(np.float64)
    phi = np.zeros(x32.shape)
    left, right, feat, thr, cover, val, starts = pack(forest)
    _forest(x32, left, right, feat, thr, cover, val, starts, W, phi)
    return phi


def compute_masks(X, rul_model, gates, configs, h_max):
    """The r0 function compute_masks with the attribution values from shap_class1."""
    x = np.asarray(X, dtype=float)
    rul = np.maximum(rul_model.predict(x), 0.0)
    cand = np.where(rul <= h_max)[0]
    per = []
    for g in gates:
        phi = shap_class1(g, x[cand])
        positive, order = phi[:, 5] > 0, np.argsort(-phi, axis=1)
        pos = np.maximum(phi, 0.0).sum(axis=1)
        x0 = x[cand].copy()
        x0[:, 5] = 0.0
        per.append({"abs": np.any(np.argsort(-np.abs(phi), axis=1)[:, :2] == 5, axis=1),
                    "signed_top": {k: positive & np.any(order[:, :k] == 5, axis=1) for k in (1, 2)},
                    "share": np.divide(np.maximum(phi[:, 5], 0.0), pos, out=np.zeros(len(cand)), where=pos > 0),
                    "delta": g.predict_proba(x[cand])[:, 1] - g.predict_proba(x0)[:, 1]})
    masks = []
    for c in configs:
        votes = [p["abs"] if c["kind"] == "abs" else p["signed_top"][c["topk"]] if c["kind"] == "signed_top"
                 else p["share"] >= c["threshold"] if c["kind"] == "signed_share" else p["delta"] > c["threshold"] for p in per]
        masks.append(np.sum(np.vstack(votes), axis=0) >= c["quorum"])
    return rul, cand, np.vstack(masks)


def verify(first=0, last=20):
    """Masks and SHAP values against the stored r0 masks and against the shap package."""
    import time

    import joblib

    import run_r1 as R
    gates = [joblib.load(R.ROOT / "data" / f"gaterf_{g}.joblib") for g in range(3)]
    for g in gates:
        g.n_jobs = 1
    todo = [("validation", s, i) for i, s in enumerate(R.r0.VAL_SEEDS)] + [("evaluation", s, i % 5) for i, s in enumerate(R.r0.EVAL_SEEDS)]
    bad = bits = rows = 0
    secs = 0.0
    for kind, seed, mi in todo[first:last]:
        with np.load(R.E5 / f"raw/pools/{kind}_{seed}.npz", allow_pickle=False) as z:
            X = z["X"].astype(float)
        with np.load(R.E5 / f"raw/masks/{kind}_{seed}.npz", allow_pickle=False) as z:
            want, cand0, rul0 = z["masks"], z["cand"], z["rul"]
        model = joblib.load(R.E5 / f"raw/rul/model_{mi}.joblib")
        t = time.perf_counter()
        rul, cand, masks = compute_masks(X, model, gates, R.r0.CONFIGS, 40)
        secs += time.perf_counter() - t
        assert np.array_equal(cand, cand0) and np.allclose(rul, rul0, rtol=0, atol=1e-9)
        bad += int((masks != want).sum())
        bits += masks.size
        rows += len(cand)
    sample = X[cand[:150]]
    ref = R.r0.shap_positive(R.r0.shap.TreeExplainer(gates[0]), sample)
    gap = float(np.abs(ref - shap_class1(gates[0], sample)).max())
    print(f"pools={len(todo[first:last])} rows={rows} mask_bits={bits} mismatches={bad} shap_max_abs_gap={gap:.2e} seconds={secs:.1f}")
    return bad


if __name__ == "__main__":
    import sys

    sys.exit(1 if verify(*(int(v) for v in sys.argv[1:3])) else 0)
