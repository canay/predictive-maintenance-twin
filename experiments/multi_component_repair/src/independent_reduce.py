#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys

import joblib
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import r2_score
import shap


RUN = Path(__file__).resolve().parents[1]
PROJECT = RUN.parents[1]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_split(cell: str, split: str) -> dict[str, np.ndarray]:
    files = sorted((RUN / "raw" / split).glob(f"{cell}_*.npz"))
    merged: dict[str, list[np.ndarray]] = {}
    for path in files:
        side = path.with_suffix(path.suffix + ".sha256")
        assert side.read_text(encoding="ascii").strip() == sha(path), path
        with np.load(path, allow_pickle=False) as z:
            for key in z.files:
                merged.setdefault(key, []).append(np.array(z[key]))
    out = {}
    for key, vals in merged.items():
        if key == "pair_indices":
            out[key] = vals[0]
        elif key.startswith("max_"):
            out[key] = np.asarray(max(float(x) for x in vals))
        else:
            out[key] = np.concatenate(vals, axis=0)
    return out


def metric(y: np.ndarray, pred: np.ndarray) -> tuple[float, float]:
    rng = float(np.max(y) - np.min(y))
    rmse = float(np.sqrt(np.mean((y - pred) ** 2)))
    return float(r2_score(y, pred)), (rmse / rng if rng > 1e-15 else float("inf"))


def adjusted(scores: np.ndarray, exact: np.ndarray) -> float:
    u = v = 0.0
    for s, truth in zip(scores, exact):
        tol = 1e-8 * max(1.0, float(np.max(np.abs(truth))))
        ties = np.flatnonzero(truth >= np.max(truth) - tol)
        if len(ties) == len(truth):
            continue
        chance = len(ties) / len(truth)
        u += float(int(np.argmax(s)) in set(ties.tolist())) - chance
        v += 1 - chance
    return u / v if v else float("nan")


def spearman(scores: np.ndarray, exact: np.ndarray) -> float:
    vals = []
    for a, b in zip(scores, exact):
        ra, rb = rankdata(a), rankdata(b)
        if np.std(ra) <= 1e-15 or np.std(rb) <= 1e-15:
            vals.append(1.0 if np.allclose(ra, rb) else 0.0)
        else:
            vals.append(float(np.corrcoef(ra, rb)[0, 1]))
    return float(np.mean(vals))


def main() -> int:
    cfg = json.loads((RUN / "config.lock.json").read_text(encoding="utf-8"))
    pidx = [cfg["observed_checkpoints"].index(x) for x in cfg["primary_checkpoints"]]
    failures: list[str] = []
    checks: dict[str, object] = {}
    centered: dict[str, np.ndarray] = {}
    margins: dict[str, float] = {}
    for cell, c in cfg["cells"].items():
        val = load_split(cell, "validation")
        risk = joblib.load(RUN / f"models/risk_{cell}.joblib")
        action = joblib.load(RUN / f"models/action_{cell}.joblib")
        X = val["features_obs"][:, pidx, :]
        V = val["c0_obs"][:, pidx, None] - val["ci_obs"][:, pidx, :]
        cell_checks: dict[str, object] = {"risk": {}, "action": {}, "counter": {}, "primary_additivity": {}}
        signed_scores = np.zeros_like(V)
        counter_scores = np.zeros_like(V)
        action_scores = np.zeros_like(V)
        risk_scores = np.zeros_like(V)
        selections = {k: np.zeros((len(X), 2), dtype=int) for k in ("signed", "counter", "risk", "action", "oracle")}
        for j, cp in enumerate(cfg["primary_checkpoints"]):
            populations = [
                ("observed", X[:, j, :], val["c0_obs"][:, pidx[j]]),
                ("noop_successor", val["succ_n_features"][:, j, :], val["succ_n_targets"][:, j]),
                (
                    "repair_successor",
                    val["succ_r_features"][:, j, :, :].reshape(-1, X.shape[-1]),
                    val["succ_r_targets"][:, j, :].reshape(-1),
                ),
            ]
            for name, xp, yp in populations:
                r2, nrmse = metric(yp, risk.predict(xp))
                cell_checks["risk"][f"{name}_{cp}"] = {"r2": r2, "nrmse": nrmse}
                if r2 < cfg["risk_r2_min"] or nrmse > cfg["risk_nrmse_max"]:
                    failures.append(f"RISK_FIDELITY_FAIL:{cell}:{name}_{cp}")

            explainer = shap.TreeExplainer(risk, feature_perturbation="tree_path_dependent", model_output="raw")
            values = np.asarray(explainer.shap_values(X[:, j, :]), dtype=float)
            base = float(np.asarray(explainer.expected_value).reshape(-1)[0])
            add = float(np.max(np.abs(risk.predict(X[:, j, :]) - (base + values.sum(axis=1)))))
            cell_checks["primary_additivity"][str(cp)] = add
            if add > 1e-8:
                failures.append(f"SHAP_ADDITIVITY_FAIL:{cell}:{cp}")
            signed = np.stack(
                [values[:, 4 * i : 4 * i + 4].sum(axis=1) for i in range(c["n_comp"])], axis=1
            )
            signed_scores[:, j, :] = signed
            Xn = val["succ_n_features"][:, j, :]
            Xr = val["succ_r_features"][:, j, :, :].reshape(-1, X.shape[-1])
            counter = risk.predict(Xn)[:, None] - risk.predict(Xr).reshape(len(X), c["n_comp"])
            counter_scores[:, j, :] = counter
            risk_scores[:, j, :] = np.stack([X[:, j, 4 * i] for i in range(c["n_comp"])], axis=1)
            action_pred = action.predict(X[:, j, :])
            action_scores[:, j, :] = action_pred
            exact = V[:, j, :]
            z = exact - exact.mean(axis=1, keepdims=True)
            r2s = [float(r2_score(z[:, i], action_pred[:, i])) for i in range(c["n_comp"])]
            a_adj = adjusted(action_pred, exact)
            cell_checks["action"][str(cp)] = {"mean_r2": float(np.mean(r2s)), "adjusted_top1": a_adj}
            if np.mean(r2s) < cfg["action_r2_min"] or a_adj < cfg["action_adjusted_top1_min"]:
                failures.append(f"ACTION_FIDELITY_FAIL:{cell}:{cp}")
            c_spear = spearman(counter, exact)
            c_adj = adjusted(counter, exact)
            cell_checks["counter"][str(cp)] = {"spearman": c_spear, "adjusted_top1": c_adj}
            if c_spear < cfg["counterfactual_spearman_min"] or c_adj < cfg["counterfactual_adjusted_top1_min"]:
                failures.append(f"COUNTERFACTUAL_FIDELITY_FAIL:{cell}:{cp}")
            if float(np.mean(np.argmax(signed, axis=1) == np.argmax(counter, axis=1))) >= 0.95 and spearman(signed, counter) >= 0.90:
                failures.append(f"ARM_INDISTINGUISHABLE_FAIL:{cell}:{cp}")
            for name, score in (("signed", signed), ("counter", counter), ("risk", risk_scores[:, j, :]), ("action", action_pred), ("oracle", exact)):
                selections[name][:, j] = np.argmax(score, axis=1)

        ci = val["ci_obs"][:, pidx, :]
        costs = {
            name: np.take_along_axis(ci, selected[..., None], axis=2).squeeze(-1).sum(axis=1)
            for name, selected in selections.items()
        }
        exact_random = ci.mean(axis=2).sum(axis=1)
        opportunity = exact_random - costs["oracle"]
        S = float(opportunity.mean())
        margins[cell] = cfg["practical_margin_fraction"] * S
        cell_checks["opportunity_scale"] = S
        for comp in ("counter", "risk", "action"):
            centered[f"{cell}:{comp}"] = costs[comp] - costs["signed"]
        processed = np.load(RUN / f"processed/validation_{cell}.npz", allow_pickle=False)
        for name in costs:
            delta = float(np.max(np.abs(costs[name] - processed[f"cost_{name}"])))
            if delta > 1e-12:
                raise AssertionError(f"processed cost mismatch {cell}:{name}:{delta}")
        checks[cell] = cell_checks

    blocks = sorted((RUN / "bootstrap/cal1_precision").glob("block_*.npz"))
    max_stats = np.concatenate([np.load(p, allow_pickle=False)["max_stats"] for p in blocks])
    q = float(np.quantile(max_stats, 0.95))
    ladder = {}
    selected_n = None
    for N in cfg["evaluation_ladder"]:
        widths = {
            key: q * float(np.std(values, ddof=1)) / math.sqrt(N)
            for key, values in centered.items()
        }
        ok = all(widths[key] <= margins[key.split(":")[0]] for key in widths)
        ladder[str(N)] = {"pass": ok, "half_widths": widths}
        if ok and selected_n is None:
            selected_n = N
    if selected_n is None:
        failures.append("MDE_UNDERPOWERED_STOP:NO_LADDER_N")

    eval_manifest = json.loads((RUN / "raw/evaluation_key_manifest.json").read_text(encoding="utf-8"))
    assert eval_manifest["instantiated"] is False
    result = {
        "status": "CAL1_FAIL_RECONSTRUCTED" if failures else "CAL1_PASS_RECONSTRUCTED",
        "failures": failures,
        "selected_n": selected_n,
        "critical": q,
        "ladder": ladder,
        "checks": checks,
        "evaluation_instantiated": False,
        "runner_false_flags_removed": [
            "interventional SHAP approximation error is not the primary tree-path additivity gate"
        ],
        "raw_batches": sum(1 for _ in (RUN / "raw").rglob("*.npz")),
        "bootstrap_blocks": len(blocks),
    }
    out = RUN / "metrics/independent_reconstruction.json"
    out.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"status": result["status"], "failure_count": len(failures), "selected_n": selected_n, "critical": q}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
