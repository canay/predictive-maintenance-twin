#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import shutil
import sys
import threading
import time
from typing import Any

import joblib
import numpy as np
import scipy
from scipy.stats import rankdata
import shap
import sklearn
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import r2_score


RUN = Path(__file__).resolve().parents[1]
PROJECT = RUN.parents[1]
UPSTREAM = (
    PROJECT
    / "experiments/multi_component_repair/external/imp_marl"
)
sys.path.insert(0, str(UPSTREAM))
from imp_marl.environments.struct_env import Struct  # noqa: E402


STATE: dict[str, Any] = {
    "phase": "startup",
    "unit": None,
    "completed": 0,
    "planned": 0,
    "inner": None,
    "checkpoint": None,
}
STOP_HEARTBEAT = threading.Event()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def atomic_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)
    path.with_suffix(path.suffix + ".sha256").write_text(
        sha256_file(path) + "\n", encoding="ascii"
    )


def valid_npz(path: Path) -> bool:
    side = path.with_suffix(path.suffix + ".sha256")
    if not path.is_file() or not side.is_file():
        return False
    if side.read_text(encoding="ascii").strip() != sha256_file(path):
        return False
    try:
        with np.load(path, allow_pickle=False) as z:
            return len(z.files) > 0
    except Exception:
        return False


def seed_from(*parts: Any) -> int:
    raw = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "little") & 0xFFFFFFFF


def process_metrics() -> dict[str, Any]:
    try:
        import psutil

        proc = psutil.Process(os.getpid())
        procs = [proc] + proc.children(recursive=True)
        return {
            "process_tree_rss": int(sum(p.memory_info().rss for p in procs if p.is_running())),
            "process_tree_cpu": float(sum(p.cpu_percent(interval=None) for p in procs if p.is_running())),
            "process_count": len(procs),
        }
    except Exception as exc:
        return {"process_metrics_error": repr(exc)}


def heartbeat_loop() -> None:
    path = RUN / "heartbeat.jsonl"
    while not STOP_HEARTBEAT.wait(30):
        row = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "pid": os.getpid(),
            **STATE,
            **process_metrics(),
        }
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, sort_keys=True) + "\n")


def start_heartbeat() -> threading.Thread:
    thread = threading.Thread(target=heartbeat_loop, daemon=True)
    thread.start()
    return thread


def canonical_snapshot_hash(s: dict[str, Any]) -> str:
    h = hashlib.sha256()
    h.update(str(s["time_step"]).encode())
    for key in ("damage_proba", "damage_proba_correlated", "alphas", "d_rate"):
        value = s[key]
        h.update(key.encode())
        if value is None:
            h.update(b"NONE")
        else:
            arr = np.ascontiguousarray(value)
            h.update(str(arr.dtype).encode())
            h.update(str(arr.shape).encode())
            h.update(arr.tobytes())
    for key in sorted(s["observations"]):
        h.update(key.encode())
        h.update(np.ascontiguousarray(s["observations"][key]).tobytes())
    rng = s["legacy_rng"]
    h.update(str(rng[0]).encode())
    h.update(np.ascontiguousarray(rng[1]).tobytes())
    h.update(str(rng[2:]).encode())
    h.update(s["history_hash"].encode())
    return h.hexdigest()


def snapshot(env: Struct, history_hash: str) -> dict[str, Any]:
    return {
        "time_step": int(env.time_step),
        "damage_proba": np.array(env.damage_proba, copy=True),
        "damage_proba_correlated": None
        if env.damage_proba_correlated is None
        else np.array(env.damage_proba_correlated, copy=True),
        "alphas": None if env.alphas is None else np.array(env.alphas, copy=True),
        "d_rate": np.array(env.d_rate, copy=True),
        "observations": {k: np.array(v, copy=True) for k, v in env.observations.items()},
        "legacy_rng": copy.deepcopy(np.random.get_state()),
        "history_hash": history_hash,
    }


def restore(config: dict[str, Any], s: dict[str, Any]) -> Struct:
    env = Struct({**config, "discount_reward": 1})
    env.time_step = int(s["time_step"])
    env.damage_proba = np.array(s["damage_proba"], copy=True)
    env.damage_proba_correlated = (
        None
        if s["damage_proba_correlated"] is None
        else np.array(s["damage_proba_correlated"], copy=True)
    )
    env.alphas = None if s["alphas"] is None else np.array(s["alphas"], copy=True)
    env.d_rate = np.array(s["d_rate"], copy=True)
    env.observations = {k: np.array(v, copy=True) for k, v in s["observations"].items()}
    np.random.set_state(copy.deepcopy(s["legacy_rng"]))
    return env


def feature(s: dict[str, Any], correlation: bool) -> np.ndarray:
    probs = np.asarray(s["damage_proba"], dtype=float)
    drate = np.asarray(s["d_rate"], dtype=float).reshape(-1)
    out: list[float] = []
    bins = np.arange(30, dtype=float) / 29.0
    for i, p in enumerate(probs):
        positive = p > 0
        entropy = -float(np.sum(p[positive] * np.log(p[positive]))) / math.log(30)
        out.extend([float(p[-1]), float(p @ bins), entropy, float(drate[i] / 30.0)])
    out.append(float(s["time_step"] / 30.0))
    if correlation:
        alpha = np.asarray(s["alphas"], dtype=float)
        positive = alpha > 0
        entropy = -float(np.sum(alpha[positive] * np.log(alpha[positive]))) / math.log(80)
        out.extend([entropy, float(alpha @ (np.arange(80, dtype=float) / 79.0))])
    arr = np.asarray(out, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError("nonfinite feature")
    return arr


def action_dict(n: int, repaired: tuple[int, ...] = (), inspected: int | None = None) -> dict[str, int]:
    acts = {f"agent_{i}": 0 for i in range(n)}
    for i in repaired:
        acts[f"agent_{i}"] = 2
    if inspected is not None:
        acts[f"agent_{inspected}"] = 1
    return acts


def branch(
    config: dict[str, Any],
    source: dict[str, Any],
    repaired: tuple[int, ...],
) -> tuple[float, float, dict[str, Any]]:
    before = canonical_snapshot_hash(source)
    env = restore(config, source)
    _, rewards, done, _ = env.step(action_dict(config["n_comp"], repaired=repaired))
    native = -float(next(iter(rewards.values())))
    successor = snapshot(env, source["history_hash"])
    while not done:
        _, rewards, done, _ = env.step(action_dict(config["n_comp"]))
        native -= float(next(iter(rewards.values())))
    pf = np.asarray(env.damage_proba[:, -1], dtype=float)
    terminal = float(env.pf_sys(pf, config["k_comp"]))
    primary = 10000.0 * terminal + 20.0 * len(repaired)
    if config["campaign_cost"] and repaired:
        primary += 5.0
    if before != canonical_snapshot_hash(source):
        raise AssertionError("source snapshot mutation")
    return primary, native, successor


def explore_root(
    cfg: dict[str, Any], cell: str, split: str, root_id: int
) -> tuple[dict[int, dict[str, Any]], str]:
    c = cfg["cells"][cell]
    env = Struct({**c, "discount_reward": 1})
    regime = "aging" if root_id % 2 == 0 else "mixed"
    probs = (0.80, 0.15, 0.05) if regime == "aging" else (0.55, 0.25, 0.20)
    history = hashlib.sha256(f"{cell}|{split}|{root_id}|{regime}".encode()).hexdigest()
    out: dict[int, dict[str, Any]] = {}
    for step in range(1, 26):
        u = np.random.default_rng(
            seed_from(cfg["namespaces"][split], cell, root_id, "action", step)
        ).random()
        kind = 0 if u < probs[0] else (1 if u < probs[0] + probs[1] else 2)
        acts = action_dict(c["n_comp"])
        component = -1
        if kind:
            component = int(
                np.random.default_rng(
                    seed_from(cfg["namespaces"][split], cell, root_id, "component", step)
                ).integers(0, c["n_comp"])
            )
            acts[f"agent_{component}"] = kind
        if sum(v != 0 for v in acts.values()) > 1:
            raise AssertionError("multiple nonzero exploration actions")
        if kind == 1:
            np.random.seed(
                seed_from(cfg["namespaces"][split], cell, root_id, "inspection", step)
            )
        _, _, _, info = env.step(acts)
        history = hashlib.sha256(
            f"{history}|{step}|{kind}|{component}|{np.asarray(info['inspection']).tolist()}".encode()
        ).hexdigest()
        if env.time_step in cfg["observed_checkpoints"]:
            out[int(env.time_step)] = snapshot(env, history)
    if sorted(out) != cfg["observed_checkpoints"]:
        raise AssertionError("checkpoint coverage")
    return out, regime


def correlated_consistency(s: dict[str, Any]) -> float:
    if s["damage_proba_correlated"] is None:
        return 0.0
    derived = np.einsum("a,iad->id", s["alphas"], s["damage_proba_correlated"])
    return float(np.max(np.abs(derived - s["damage_proba"])))


def pack_batch(cfg: dict[str, Any], cell: str, split: str, start: int, stop: int) -> dict[str, Any]:
    c = cfg["cells"][cell]
    n = c["n_comp"]
    cps = cfg["observed_checkpoints"]
    primary = cfg["primary_checkpoints"]
    pairs = list(itertools.combinations(range(n), 2)) if n == 5 else []
    rows: list[dict[str, Any]] = []
    max_repeat = 0.0
    max_corr = 0.0
    for local, root_id in enumerate(range(start, stop)):
        STATE["inner"] = {"cell": cell, "split": split, "root": root_id, "batch_progress": local}
        states, regime = explore_root(cfg, cell, split, root_id)
        row: dict[str, Any] = {
            "root_id": root_id,
            "regime": 0 if regime == "aging" else 1,
            "features": [],
            "c0": [],
            "ci": [],
            "native0": [],
            "nativei": [],
            "pair_costs": [],
            "succ_n_features": [],
            "succ_n_targets": [],
            "succ_r_features": [],
            "succ_r_targets": [],
            "state_hashes": [],
            "history_hashes": [],
            "damage": [],
            "drate": [],
            "observations": [],
            "rng_keys": [],
            "rng_pos": [],
            "rng_has_gauss": [],
            "rng_cached": [],
        }
        corr_states: list[np.ndarray] = []
        alpha_states: list[np.ndarray] = []
        for cp in cps:
            s = states[cp]
            max_corr = max(max_corr, correlated_consistency(s))
            row["features"].append(feature(s, c["env_correlation"]))
            row["state_hashes"].append(canonical_snapshot_hash(s))
            row["history_hashes"].append(s["history_hash"])
            row["damage"].append(s["damage_proba"])
            row["drate"].append(s["d_rate"].reshape(-1))
            row["observations"].append(np.stack(list(s["observations"].values())))
            rng = s["legacy_rng"]
            row["rng_keys"].append(rng[1])
            row["rng_pos"].append(rng[2])
            row["rng_has_gauss"].append(rng[3])
            row["rng_cached"].append(rng[4])
            if c["env_correlation"]:
                corr_states.append(s["damage_proba_correlated"])
                alpha_states.append(s["alphas"])
            c0, n0, succ_n = branch(c, s, ())
            ci: list[float] = []
            ni: list[float] = []
            succ_r_list: list[dict[str, Any]] = []
            for i in range(n):
                value, native, succ = branch(c, s, (i,))
                ci.append(value)
                ni.append(native)
                succ_r_list.append(succ)
            pair_costs = [branch(c, s, pair)[0] for pair in pairs]
            if split == "engineering":
                repeat = [branch(c, s, ())[0]] + [branch(c, s, (i,))[0] for i in range(n)]
                max_repeat = max(max_repeat, abs(repeat[0] - c0))
                if ci:
                    max_repeat = max(max_repeat, float(np.max(np.abs(np.asarray(repeat[1:]) - ci))))
            row["c0"].append(c0)
            row["ci"].append(ci)
            row["native0"].append(n0)
            row["nativei"].append(ni)
            row["pair_costs"].append(pair_costs)
            if cp in primary:
                row["succ_n_features"].append(feature(succ_n, c["env_correlation"]))
                row["succ_n_targets"].append(branch(c, succ_n, ())[0])
                r_features: list[np.ndarray] = []
                r_targets: list[float] = []
                for succ in succ_r_list:
                    r_features.append(feature(succ, c["env_correlation"]))
                    r_targets.append(branch(c, succ, ())[0])
                row["succ_r_features"].append(r_features)
                row["succ_r_targets"].append(r_targets)
        if c["env_correlation"]:
            row["corr"] = corr_states
            row["alphas"] = alpha_states
        rows.append(row)
    arrays: dict[str, Any] = {
        "root_ids": np.asarray([r["root_id"] for r in rows], dtype=np.int64),
        "regimes": np.asarray([r["regime"] for r in rows], dtype=np.int8),
        "features_obs": np.asarray([r["features"] for r in rows]),
        "c0_obs": np.asarray([r["c0"] for r in rows]),
        "ci_obs": np.asarray([r["ci"] for r in rows]),
        "native0_obs": np.asarray([r["native0"] for r in rows]),
        "nativei_obs": np.asarray([r["nativei"] for r in rows]),
        "pair_costs_obs": np.asarray([r["pair_costs"] for r in rows]),
        "pair_indices": np.asarray(pairs, dtype=np.int8).reshape(-1, 2),
        "succ_n_features": np.asarray([r["succ_n_features"] for r in rows]),
        "succ_n_targets": np.asarray([r["succ_n_targets"] for r in rows]),
        "succ_r_features": np.asarray([r["succ_r_features"] for r in rows]),
        "succ_r_targets": np.asarray([r["succ_r_targets"] for r in rows]),
        "state_hashes": np.asarray([r["state_hashes"] for r in rows], dtype="U64"),
        "history_hashes": np.asarray([r["history_hashes"] for r in rows], dtype="U64"),
        "damage_obs": np.asarray([r["damage"] for r in rows]),
        "drate_obs": np.asarray([r["drate"] for r in rows]),
        "observations_obs": np.asarray([r["observations"] for r in rows]),
        "rng_keys": np.asarray([r["rng_keys"] for r in rows], dtype=np.uint32),
        "rng_pos": np.asarray([r["rng_pos"] for r in rows], dtype=np.int32),
        "rng_has_gauss": np.asarray([r["rng_has_gauss"] for r in rows], dtype=np.int8),
        "rng_cached": np.asarray([r["rng_cached"] for r in rows], dtype=float),
        "max_repeat_diff": np.asarray(max_repeat),
        "max_correlated_marginal_diff": np.asarray(max_corr),
    }
    if c["env_correlation"]:
        arrays["damage_correlated_obs"] = np.asarray([r["corr"] for r in rows])
        arrays["alphas_obs"] = np.asarray([r["alphas"] for r in rows])
    return arrays


def evaluation_key_manifest(cfg: dict[str, Any]) -> None:
    path = RUN / "raw/evaluation_key_manifest.json"
    if path.exists():
        return
    cells: dict[str, Any] = {}
    for cell in cfg["cells"]:
        keys = []
        for i in range(cfg["evaluation_max_roots"]):
            regime = "aging" if i % 2 == 0 else "mixed"
            token = hashlib.sha256(
                f"{cfg['namespaces']['evaluation']}|{cell}|{i}|{regime}".encode()
            ).hexdigest()
            keys.append({"root_id": i, "regime": regime, "key_sha256": token})
        cells[cell] = keys
    payload = {"instantiated": False, "ordering": "strict_regime_alternating", "cells": cells}
    payload["ordered_keys_sha256"] = hashlib.sha256(
        json.dumps(cells, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    atomic_json(path, payload)


def generate(cfg: dict[str, Any], failure_smoke: bool, resume: bool) -> int:
    evaluation_key_manifest(cfg)
    split_counts = {
        "engineering": cfg["engineering_roots"],
        "training": cfg["training_roots"],
        "validation": cfg["validation_roots"],
    }
    units = []
    for split, count in split_counts.items():
        for cell in cfg["cells"]:
            for start in range(0, count, cfg["batch_roots"]):
                units.append((split, cell, start, min(start + cfg["batch_roots"], count)))
    STATE.update({"phase": "generate", "planned": len(units), "completed": 0})
    newly_completed = 0
    skipped_validated: list[str] = []
    for idx, (split, cell, start, stop) in enumerate(units):
        path = RUN / f"raw/{split}/{cell}_{start:04d}_{stop:04d}.npz"
        if resume and valid_npz(path):
            skipped_validated.append(str(path.relative_to(RUN)))
            STATE["completed"] = idx + 1
            STATE["checkpoint"] = str(path)
            continue
        STATE["unit"] = f"{split}:{cell}:{start}-{stop}"
        arrays = pack_batch(cfg, cell, split, start, stop)
        atomic_npz(path, **arrays)
        STATE["completed"] = idx + 1
        STATE["checkpoint"] = str(path)
        newly_completed += 1
        if failure_smoke and newly_completed == 2:
            atomic_json(
                RUN / "controlled_stop.json",
                {"status": "CONTROLLED_STOP", "exit_code": 75, "completed_units": 2},
            )
            return 75
    atomic_json(
        RUN / "resume_validation.json",
        {"status": "PASS", "skipped_validated": skipped_validated, "count": len(skipped_validated)},
    )
    return 0


def load_split(cell: str, split: str) -> dict[str, np.ndarray]:
    files = sorted((RUN / f"raw/{split}").glob(f"{cell}_*.npz"))
    if not files:
        raise FileNotFoundError(f"no {split} batches for {cell}")
    merged: dict[str, list[np.ndarray]] = {}
    constants = {"pair_indices", "max_repeat_diff", "max_correlated_marginal_diff"}
    for path in files:
        if not valid_npz(path):
            raise ValueError(f"invalid batch: {path}")
        with np.load(path, allow_pickle=False) as z:
            for key in z.files:
                merged.setdefault(key, []).append(np.array(z[key]))
    out: dict[str, np.ndarray] = {}
    for key, values in merged.items():
        if key == "pair_indices":
            out[key] = values[0]
        elif key.startswith("max_"):
            out[key] = np.asarray(max(float(v) for v in values))
        else:
            out[key] = np.concatenate(values, axis=0)
    return out


def model_factory(cfg: dict[str, Any], seed: int) -> ExtraTreesRegressor:
    return ExtraTreesRegressor(
        n_estimators=cfg["n_estimators"],
        criterion="squared_error",
        min_samples_leaf=cfg["min_samples_leaf"],
        max_features=cfg["max_features"],
        bootstrap=False,
        n_jobs=cfg["n_jobs"],
        random_state=seed,
    )


def metric_pair(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    target_range = float(np.max(y) - np.min(y))
    rmse = float(np.sqrt(np.mean((y - pred) ** 2)))
    return {
        "r2": float(r2_score(y, pred)) if len(y) > 1 else float("nan"),
        "nrmse": rmse / target_range if target_range > 1e-15 else float("inf"),
        "target_range": target_range,
        "rmse": rmse,
    }


def adjusted_top1(scores: np.ndarray, exact: np.ndarray) -> tuple[float, int, int]:
    u = 0.0
    v = 0.0
    excluded = 0
    for score, truth in zip(scores, exact):
        tol = 1e-8 * max(1.0, float(np.max(np.abs(truth))))
        ties = np.flatnonzero(truth >= np.max(truth) - tol)
        if len(ties) == len(truth):
            excluded += 1
            continue
        success = float(int(np.argmax(score)) in set(ties.tolist()))
        chance = len(ties) / len(truth)
        u += success - chance
        v += 1.0 - chance
    return (u / v if v > 0 else float("nan"), len(scores) - excluded, excluded)


def mean_spearman(scores: np.ndarray, exact: np.ndarray) -> float:
    vals = []
    for a, b in zip(scores, exact):
        ra, rb = rankdata(a), rankdata(b)
        if np.std(ra) <= 1e-15 or np.std(rb) <= 1e-15:
            vals.append(1.0 if np.allclose(ra, rb) else 0.0)
        else:
            vals.append(float(np.corrcoef(ra, rb)[0, 1]))
    return float(np.mean(vals))


def shap_values(model: ExtraTreesRegressor, X: np.ndarray) -> tuple[np.ndarray, float]:
    exp = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent", model_output="raw")
    values = np.asarray(exp.shap_values(X), dtype=float)
    if values.ndim == 3 and values.shape[-1] == 1:
        values = values[..., 0]
    base = float(np.asarray(exp.expected_value).reshape(-1)[0])
    err = float(np.max(np.abs(model.predict(X) - (base + np.sum(values, axis=1)))))
    return values, err


def group_scores(values: np.ndarray, n: int) -> np.ndarray:
    return np.stack([np.sum(values[:, 4 * i : 4 * i + 4], axis=1) for i in range(n)], axis=1)


def select_background(cfg: dict[str, Any], cell: str, train: dict[str, np.ndarray]) -> np.ndarray:
    X = train["features_obs"]
    regimes = train["regimes"]
    chosen: list[np.ndarray] = []
    quota_base, extra = divmod(256, 10)
    group_no = 0
    for regime in (0, 1):
        for cp_idx in range(5):
            candidates = X[regimes == regime, cp_idx, :]
            quota = quota_base + (1 if group_no < extra else 0)
            order = np.random.default_rng(
                seed_from(cfg["namespaces"]["training"], cell, "background", regime, cp_idx)
            ).permutation(len(candidates))
            chosen.append(candidates[order[:quota]])
            group_no += 1
    bg = np.concatenate(chosen, axis=0)
    if bg.shape[0] != 256:
        raise AssertionError("background size")
    return bg


def permutation_diagnostic(
    cfg: dict[str, Any], cell: str, model: ExtraTreesRegressor, X: np.ndarray, scores: np.ndarray
) -> dict[str, float]:
    n = cfg["cells"][cell]["n_comp"]
    Xp = np.array(X, copy=True)
    perms: list[np.ndarray] = []
    for row in range(len(X)):
        perm = np.random.default_rng(
            seed_from(cfg["namespaces"]["validation"], cell, "exchange", row)
        ).permutation(n)
        perms.append(perm)
        for j in range(n):
            Xp[row, 4 * j : 4 * j + 4] = X[row, 4 * perm[j] : 4 * perm[j] + 4]
    pred0 = model.predict(X)
    predp = model.predict(Xp)
    vals_p, _ = shap_values(model, Xp)
    grouped_p = group_scores(vals_p, n)
    unpermuted = np.empty_like(grouped_p)
    for row, perm in enumerate(perms):
        for j, original in enumerate(perm):
            unpermuted[row, original] = grouped_p[row, j]
    target_range = max(1e-15, float(np.max(pred0) - np.min(pred0)))
    return {
        "prediction_nmae": float(np.mean(np.abs(predp - pred0)) / target_range),
        "top1_flip_rate": float(np.mean(np.argmax(scores, axis=1) != np.argmax(unpermuted, axis=1))),
    }


def bootstrap_lower(values: np.ndarray, seed_ns: int, cell: str, reps: int = 100000) -> float:
    means = np.empty(reps, dtype=float)
    n = len(values)
    for r in range(reps):
        idx = np.random.default_rng(seed_from(seed_ns, "opportunity", cell, r)).integers(0, n, n)
        means[r] = np.mean(values[idx])
    return float(np.quantile(means, 0.025))


def build_cell_models(cfg: dict[str, Any], cell: str) -> dict[str, Any]:
    c = cfg["cells"][cell]
    n = c["n_comp"]
    train = load_split(cell, "training")
    val = load_split(cell, "validation")
    X_obs = train["features_obs"].reshape(-1, train["features_obs"].shape[-1])
    y_obs = train["c0_obs"].reshape(-1)
    Xn = train["succ_n_features"].reshape(-1, X_obs.shape[1])
    yn = train["succ_n_targets"].reshape(-1)
    Xr = train["succ_r_features"].reshape(-1, X_obs.shape[1])
    yr = train["succ_r_targets"].reshape(-1)
    Xrisk = np.concatenate([X_obs, Xn, Xr], axis=0)
    yrisk = np.concatenate([y_obs, yn, yr], axis=0)
    risk_seed = seed_from(cfg["namespaces"]["training"], cell, "risk_model")
    risk = model_factory(cfg, risk_seed).fit(Xrisk, yrisk)
    repeat = model_factory(cfg, risk_seed).fit(Xrisk, yrisk)
    repeat_hash = hashlib.sha256(repeat.predict(Xrisk[:512]).tobytes()).hexdigest()
    first_hash = hashlib.sha256(risk.predict(Xrisk[:512]).tobytes()).hexdigest()
    if repeat_hash != first_hash:
        raise AssertionError("risk repeat-fit hash")

    V_train = train["c0_obs"][..., None] - train["ci_obs"]
    Z_train = V_train - np.mean(V_train, axis=-1, keepdims=True)
    action_seed = seed_from(cfg["namespaces"]["training"], cell, "action_model")
    action = model_factory(cfg, action_seed).fit(X_obs, Z_train.reshape(-1, n))
    action_repeat = model_factory(cfg, action_seed).fit(X_obs, Z_train.reshape(-1, n))
    if not np.array_equal(action.predict(X_obs[:512]), action_repeat.predict(X_obs[:512])):
        raise AssertionError("action repeat-fit hash")

    model_dir = RUN / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(risk, model_dir / f"risk_{cell}.joblib")
    joblib.dump(action, model_dir / f"action_{cell}.joblib")
    bg = select_background(cfg, cell, train)
    np.save(model_dir / f"background_{cell}.npy", bg)

    pidx = [cfg["observed_checkpoints"].index(x) for x in cfg["primary_checkpoints"]]
    Xv = val["features_obs"][:, pidx, :]
    Vv = val["c0_obs"][:, pidx, None] - val["ci_obs"][:, pidx, :]
    risk_metrics: dict[str, Any] = {}
    action_metrics: dict[str, Any] = {}
    cf_metrics: dict[str, Any] = {}
    selections: dict[str, np.ndarray] = {
        k: np.zeros((len(Xv), 2), dtype=np.int8)
        for k in ("signed", "counter", "risk", "action", "random", "oracle", "shuffled")
    }
    signed_scores_all = np.zeros((len(Xv), 2, n))
    counter_scores_all = np.zeros_like(signed_scores_all)
    action_scores_all = np.zeros_like(signed_scores_all)
    risk_scores_all = np.zeros_like(signed_scores_all)
    shap_errors = []
    exchange = []
    for j, cp in enumerate(cfg["primary_checkpoints"]):
        Xcp = Xv[:, j, :]
        ycp = val["c0_obs"][:, pidx[j]]
        risk_metrics[f"observed_{cp}"] = metric_pair(ycp, risk.predict(Xcp))
        Xnv = val["succ_n_features"][:, j, :]
        ynv = val["succ_n_targets"][:, j]
        risk_metrics[f"noop_successor_{cp}"] = metric_pair(ynv, risk.predict(Xnv))
        Xrv = val["succ_r_features"][:, j, :, :].reshape(-1, Xcp.shape[1])
        yrv = val["succ_r_targets"][:, j, :].reshape(-1)
        risk_metrics[f"repair_successor_{cp}"] = metric_pair(yrv, risk.predict(Xrv))

        values, add_err = shap_values(risk, Xcp)
        shap_errors.append(add_err)
        signed = group_scores(values, n)
        signed_scores_all[:, j, :] = signed
        counter = risk.predict(Xnv)[:, None] - risk.predict(Xrv).reshape(len(Xcp), n)
        counter_scores_all[:, j, :] = counter
        risk_scores = np.stack([Xcp[:, 4 * i] for i in range(n)], axis=1)
        risk_scores_all[:, j, :] = risk_scores
        action_scores = action.predict(Xcp)
        action_scores_all[:, j, :] = action_scores

        exact = Vv[:, j, :]
        Z = exact - np.mean(exact, axis=1, keepdims=True)
        pred_z = action_scores
        r2s = [float(r2_score(Z[:, i], pred_z[:, i])) for i in range(n)]
        a_adj, a_used, a_excl = adjusted_top1(pred_z, exact)
        action_metrics[str(cp)] = {
            "component_r2": r2s,
            "mean_component_r2": float(np.mean(r2s)),
            "adjusted_top1": a_adj,
            "used": a_used,
            "excluded": a_excl,
        }
        c_adj, c_used, c_excl = adjusted_top1(counter, exact)
        cf_metrics[str(cp)] = {
            "mean_spearman": mean_spearman(counter, exact),
            "adjusted_top1": c_adj,
            "used": c_used,
            "excluded": c_excl,
            "signed_counter_top1_agreement": float(
                np.mean(np.argmax(signed, axis=1) == np.argmax(counter, axis=1))
            ),
            "signed_counter_mean_spearman": mean_spearman(signed, counter),
        }
        exchange.append(permutation_diagnostic(cfg, cell, risk, Xcp, signed))

        selections["signed"][:, j] = np.argmax(signed, axis=1)
        selections["counter"][:, j] = np.argmax(counter, axis=1)
        selections["risk"][:, j] = np.argmax(risk_scores, axis=1)
        selections["action"][:, j] = np.argmax(action_scores, axis=1)
        selections["oracle"][:, j] = np.argmax(exact, axis=1)
        for root in range(len(Xcp)):
            selections["random"][root, j] = int(
                np.random.default_rng(
                    seed_from(cfg["namespaces"]["negative_control"], cell, root, cp, "random")
                ).integers(0, n)
            )
            perm = np.random.default_rng(
                seed_from(cfg["namespaces"]["negative_control"], cell, root, cp, "shuffle")
            ).permutation(n)
            selections["shuffled"][root, j] = int(np.argmax(signed[root, perm]))
            selections["shuffled"][root, j] = int(perm[selections["shuffled"][root, j]])

    background_masker = shap.maskers.Independent(bg, max_samples=256)
    if np.asarray(background_masker.data).shape[0] != 256:
        raise AssertionError("interventional background subsampled")
    interventional = shap.TreeExplainer(
        risk,
        data=background_masker,
        feature_perturbation="interventional",
        model_output="raw",
    )
    inter_values = np.asarray(interventional.shap_values(Xv.reshape(-1, Xv.shape[-1])), dtype=float)
    if inter_values.ndim == 3 and inter_values.shape[-1] == 1:
        inter_values = inter_values[..., 0]
    inter_error = float(
        np.max(
            np.abs(
                risk.predict(Xv.reshape(-1, Xv.shape[-1]))
                - (float(np.asarray(interventional.expected_value).reshape(-1)[0]) + inter_values.sum(axis=1))
            )
        )
    )

    costs: dict[str, np.ndarray] = {}
    ci_primary = val["ci_obs"][:, pidx, :]
    for name, sel in selections.items():
        costs[name] = np.sum(
            np.take_along_axis(ci_primary, sel[..., None], axis=2).squeeze(-1), axis=1
        )
    random_expectation = np.sum(np.mean(ci_primary, axis=2), axis=1)
    opportunity = random_expectation - costs["oracle"]
    S = float(np.mean(opportunity))
    S_lower = bootstrap_lower(opportunity, cfg["namespaces"]["bootstrap"], cell)
    margin = cfg["practical_margin_fraction"] * S

    geom: dict[str, Any] = {"checkpoint_counts": {}, "panel_both_count": 0}
    nondegenerate = np.zeros((len(Xv), 2), dtype=bool)
    for j, cp in enumerate(cfg["primary_checkpoints"]):
        exact = Vv[:, j, :]
        spans = np.max(exact, axis=1) - np.min(exact, axis=1)
        tols = 1e-8 * np.maximum(1.0, np.max(np.abs(exact), axis=1))
        nondegenerate[:, j] = spans > tols
        geom["checkpoint_counts"][str(cp)] = int(np.sum(nondegenerate[:, j]))
    geom["panel_both_count"] = int(np.sum(np.all(nondegenerate, axis=1)))

    output = {
        "cell": cell,
        "risk_metrics": risk_metrics,
        "action_metrics": action_metrics,
        "counterfactual_metrics": cf_metrics,
        "shap_additivity_max": float(max(shap_errors)),
        "interventional_additivity_max": inter_error,
        "exchangeability": exchange,
        "opportunity_scale": S,
        "opportunity_lower_95": S_lower,
        "margin": margin,
        "value_geometry": geom,
        "repeat_prediction_sha256": first_hash,
        "background_sha256": sha256_file(model_dir / f"background_{cell}.npy"),
        "max_training_repeat_cost_diff": float(load_split(cell, "engineering")["max_repeat_diff"]),
        "max_correlated_marginal_diff": float(load_split(cell, "engineering")["max_correlated_marginal_diff"]),
    }
    arrays = {
        "root_ids": val["root_ids"],
        "regimes": val["regimes"],
        "V_primary": Vv,
        "nondegenerate": nondegenerate.astype(np.int8),
        "signed_scores": signed_scores_all,
        "counter_scores": counter_scores_all,
        "risk_scores": risk_scores_all,
        "action_scores": action_scores_all,
        "ci_primary": ci_primary,
        "opportunity": opportunity,
    }
    for name, value in costs.items():
        arrays[f"cost_{name}"] = value
        arrays[f"selection_{name}"] = selections[name]
    atomic_npz(RUN / f"processed/validation_{cell}.npz", **arrays)
    atomic_json(RUN / f"metrics/cell_{cell}.json", output)
    return output


def fit_models(cfg: dict[str, Any]) -> dict[str, Any]:
    STATE.update({"phase": "fit", "planned": len(cfg["cells"]), "completed": 0})
    outputs = {}
    for idx, cell in enumerate(cfg["cells"]):
        STATE["unit"] = f"fit:{cell}"
        outputs[cell] = build_cell_models(cfg, cell)
        STATE["completed"] = idx + 1
        STATE["checkpoint"] = str(RUN / f"metrics/cell_{cell}.json")
    return outputs


def precision_bootstrap(cfg: dict[str, Any], cells: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    comparators = ("counter", "risk", "action")
    centered: dict[str, np.ndarray] = {}
    sds: dict[str, float] = {}
    for cell in cfg["cells"]:
        with np.load(RUN / f"processed/validation_{cell}.npz", allow_pickle=False) as z:
            signed = z["cost_signed"]
            for comp in comparators:
                key = f"{cell}:{comp}"
                d = np.asarray(z[f"cost_{comp}"] - signed, dtype=float)
                centered[key] = d - np.mean(d)
                sds[key] = float(np.std(d, ddof=1))
    keys = list(centered)
    max_stats = np.empty(cfg["bootstrap_replicates"], dtype=float)
    zero_denom = 0
    block_dir = RUN / "bootstrap/cal1_precision"
    block_dir.mkdir(parents=True, exist_ok=True)
    reps = cfg["bootstrap_replicates"]
    block = cfg["bootstrap_block"]
    STATE.update({"phase": "precision_bootstrap", "planned": reps // block, "completed": 0})
    for bstart in range(0, reps, block):
        bstop = min(bstart + block, reps)
        path = block_dir / f"block_{bstart:06d}_{bstop:06d}.npz"
        if valid_npz(path):
            with np.load(path, allow_pickle=False) as z:
                vals = z["max_stats"]
        else:
            vals = np.zeros(bstop - bstart, dtype=float)
            for off, r in enumerate(range(bstart, bstop)):
                current = []
                for cell in cfg["cells"]:
                    n = len(next(v for k, v in centered.items() if k.startswith(cell + ":")))
                    idx = np.random.default_rng(
                        seed_from(cfg["namespaces"]["bootstrap"], "cal1_precision", r, cell)
                    ).integers(0, n, n)
                    for comp in comparators:
                        key = f"{cell}:{comp}"
                        sample = centered[key][idx]
                        denom = float(np.std(sample, ddof=1) / math.sqrt(n))
                        if sds[key] <= 1e-15 or denom <= 1e-15:
                            if sds[key] > 1e-15:
                                zero_denom += 1
                            current.append(0.0)
                        else:
                            current.append(abs(float(np.mean(sample) / denom)))
                vals[off] = max(current)
            atomic_npz(path, max_stats=vals)
        max_stats[bstart:bstop] = vals
        STATE["completed"] = bstop // block
        STATE["checkpoint"] = str(path)
    q = float(np.quantile(max_stats, 0.95))
    ladder: dict[str, Any] = {}
    selected = None
    for N in cfg["evaluation_ladder"]:
        widths = {
            key: (0.0 if sds[key] <= 1e-15 else q * sds[key] / math.sqrt(N))
            for key in keys
        }
        ok = all(widths[key] <= cells[key.split(":")[0]]["margin"] for key in keys)
        ladder[str(N)] = {"pass": ok, "half_widths": widths}
        if ok and selected is None:
            selected = N
    return q, {"critical": q, "zero_denom_events": zero_denom, "ladder": ladder, "selected_n": selected}


def gate_reduce(cfg: dict[str, Any], cells: dict[str, Any]) -> dict[str, Any]:
    q, precision = precision_bootstrap(cfg, cells)
    failures: list[str] = []
    exchange_flags: list[str] = []
    for cell, m in cells.items():
        for name, metric in m["risk_metrics"].items():
            if metric["r2"] < cfg["risk_r2_min"] or metric["nrmse"] > cfg["risk_nrmse_max"]:
                failures.append(f"RISK_FIDELITY_FAIL:{cell}:{name}")
        if m["shap_additivity_max"] > 1e-8 or m["interventional_additivity_max"] > 1e-8:
            failures.append(f"SHAP_ADDITIVITY_FAIL:{cell}")
        for cp, metric in m["action_metrics"].items():
            if metric["mean_component_r2"] < cfg["action_r2_min"] or metric["adjusted_top1"] < cfg["action_adjusted_top1_min"]:
                failures.append(f"ACTION_FIDELITY_FAIL:{cell}:{cp}")
        for cp, metric in m["counterfactual_metrics"].items():
            if metric["mean_spearman"] < cfg["counterfactual_spearman_min"] or metric["adjusted_top1"] < cfg["counterfactual_adjusted_top1_min"]:
                failures.append(f"COUNTERFACTUAL_FIDELITY_FAIL:{cell}:{cp}")
            if metric["signed_counter_top1_agreement"] >= 0.95 and metric["signed_counter_mean_spearman"] >= 0.90:
                failures.append(f"ARM_INDISTINGUISHABLE_FAIL:{cell}:{cp}")
        geom = m["value_geometry"]
        if geom["panel_both_count"] < cfg["nondegenerate_min_count"] or any(
            v < cfg["nondegenerate_min_count"] for v in geom["checkpoint_counts"].values()
        ):
            failures.append(f"VALUE_GEOMETRY_FAIL:{cell}")
        if not (m["opportunity_scale"] > 0 and m["opportunity_lower_95"] > 0):
            failures.append(f"OPPORTUNITY_FAIL:{cell}")
        if m["max_training_repeat_cost_diff"] > 1e-12:
            failures.append(f"COST_REPEAT_FAIL:{cell}")
        if m["max_correlated_marginal_diff"] > 1e-12:
            failures.append(f"CORRELATED_MARGINAL_FAIL:{cell}")
        for cp_idx, ex in enumerate(m["exchangeability"]):
            if ex["prediction_nmae"] > cfg["exchangeability_prediction_nmae_max"] or ex["top1_flip_rate"] > cfg["exchangeability_top1_flip_max"]:
                exchange_flags.append(f"EXCHANGEABILITY_SENSITIVITY_FAIL:{cell}:{cfg['primary_checkpoints'][cp_idx]}")
    if precision["zero_denom_events"] >= cfg["bootstrap_replicates"] * 12 * 0.01:
        failures.append("MDE_UNDERPOWERED_STOP:ZERO_DENOM")
    if precision["selected_n"] is None:
        failures.append("MDE_UNDERPOWERED_STOP:NO_LADDER_N")
    decision = {
        "status": "CAL1_PASS" if not failures else "CAL1_FAIL",
        "evaluation_namespace": "AUTHORIZED_PREFIX" if not failures else "RETIRED_UNOPENED",
        "failures": failures,
        "interpretation_bounds": exchange_flags,
        "selected_evaluation_n": precision["selected_n"] if not failures else None,
        "precision": precision,
        "cells": cells,
        "evaluation_instantiated": False,
    }
    atomic_json(RUN / "metrics/cal1_decision.json", decision)
    return decision


def environment_lock(cfg: dict[str, Any]) -> dict[str, Any]:
    values = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "shap": shap.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "blas": np.__config__.CONFIG.get("Build Dependencies", {}).get("blas", {}),
    }
    for key in ("python", "numpy", "scipy", "scikit_learn", "shap"):
        if values[key] != cfg[key]:
            raise RuntimeError(f"environment drift {key}: {values[key]} != {cfg[key]}")
    atomic_json(RUN / "environment.lock.observed.json", values)
    return values


def verify(cfg: dict[str, Any]) -> dict[str, Any]:
    issues = []
    protocol = PROJECT / "MD/02_design/imp_marl_explanation_action_preregistration.md"
    if sha256_file(protocol) != cfg["protocol_sha256"]:
        issues.append("protocol hash drift")
    source = UPSTREAM / "imp_marl/environments/struct_env.py"
    if sha256_file(source) != cfg["struct_env_sha256"]:
        issues.append("struct_env hash drift")
    for split, count in (
        ("engineering", cfg["engineering_roots"]),
        ("training", cfg["training_roots"]),
        ("validation", cfg["validation_roots"]),
    ):
        for cell in cfg["cells"]:
            files = list((RUN / f"raw/{split}").glob(f"{cell}_*.npz"))
            if sum(len(np.load(p, allow_pickle=False)["root_ids"]) for p in files if valid_npz(p)) != count:
                issues.append(f"batch coverage {split}:{cell}")
    manifest_path = RUN / "raw/evaluation_key_manifest.json"
    if not manifest_path.exists():
        issues.append("evaluation key manifest missing")
    else:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("instantiated") is not False:
            issues.append("evaluation instantiated")
        for cell, keys in manifest.get("cells", {}).items():
            for N in cfg["evaluation_ladder"]:
                regimes = [x["regime"] for x in keys[:N]]
                if regimes.count("aging") != N // 2 or regimes.count("mixed") != N // 2:
                    issues.append(f"prefix imbalance {cell}:{N}")
    result = {"status": "PASS" if not issues else "FAIL", "issues": issues}
    atomic_json(RUN / "verification.json", result)
    return result


def build_manifest(cfg: dict[str, Any]) -> None:
    inputs = [
        PROJECT / "MD/02_design/imp_marl_explanation_action_preregistration.md",
        PROJECT / "MD/02_design/imp_marl_cal0_protocol.md",
        PROJECT / "MD/05_experiments/IMP_MARL_CAL0_RESULTS_20260828.md",
        UPSTREAM / "imp_marl/environments/struct_env.py",
        UPSTREAM / "imp_marl/environments/pomdp_models/Dr3031C10.npz",
        UPSTREAM / "imp_marl/environments/pomdp_models/Dr3031_H08.npz",
        RUN / "config.lock.json",
        Path(__file__),
    ]
    output_paths = []
    for folder in ("raw", "processed", "models", "metrics", "bootstrap"):
        output_paths.extend(p for p in (RUN / folder).rglob("*") if p.is_file())
    output_paths.extend(p for p in (RUN / "environment.lock.observed.json", RUN / "verification.json") if p.exists())
    payload = {
        "inputs": {str(p.relative_to(PROJECT)): sha256_file(p) for p in inputs},
        "outputs": {str(p.relative_to(RUN)): sha256_file(p) for p in sorted(set(output_paths))},
        "evaluation_instantiated": False,
    }
    atomic_json(RUN / "run_manifest.json", payload)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(RUN / "config.lock.json"))
    ap.add_argument("--phase", choices=("generate", "fit", "precision", "all", "verify"), default="all")
    ap.add_argument("--failure-smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    RUN.mkdir(parents=True, exist_ok=True)
    thread = start_heartbeat()
    start = time.perf_counter()
    try:
        environment_lock(cfg)
        if args.phase in ("generate", "all"):
            rc = generate(cfg, args.failure_smoke, args.resume)
            if rc == 75:
                return 75
        cells = None
        if args.phase in ("fit", "all"):
            cells = fit_models(cfg)
        if args.phase in ("precision", "all"):
            if cells is None:
                cells = {
                    cell: json.loads((RUN / f"metrics/cell_{cell}.json").read_text(encoding="utf-8"))
                    for cell in cfg["cells"]
                }
            decision = gate_reduce(cfg, cells)
            print(json.dumps({"cal1_status": decision["status"], "failures": decision["failures"], "selected_n": decision["selected_evaluation_n"]}))
        if args.phase in ("verify", "all"):
            result = verify(cfg)
            if result["status"] != "PASS":
                raise RuntimeError(result)
        build_manifest(cfg)
        atomic_json(
            RUN / "terminal_status.json",
            {"status": "completed", "exit_code": 0, "elapsed_seconds": time.perf_counter() - start},
        )
        return 0
    except Exception as exc:
        atomic_json(
            RUN / "terminal_status.json",
            {"status": "failed", "exit_code": 1, "elapsed_seconds": time.perf_counter() - start, "error": repr(exc)},
        )
        raise
    finally:
        STOP_HEARTBEAT.set()
        thread.join(timeout=2)


if __name__ == "__main__":
    raise SystemExit(main())
