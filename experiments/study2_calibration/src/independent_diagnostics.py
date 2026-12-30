#!/usr/bin/env python3
"""Reconstruct CAL1 diagnostic quantities from frozen validation artifacts.

Date/time: 2026-08-31 00:40 +03:00
Operation ID: f08-round-a-evidence-closure-20260831

This script does not instantiate the retired evaluation namespace. It reads the
frozen validation roots, models, configuration, and deterministic bootstrap
namespace to bind three descriptive diagnostics used by the manuscript:
component-relabel spread, exact-zero paired contrasts, and a fixed-full-sample
SD max-|Z| sensitivity statistic.
"""

from __future__ import annotations

import hashlib
from itertools import permutations
import json
from pathlib import Path

import joblib
import numpy as np


RUN = Path(__file__).resolve().parents[1]
COMPARATORS = ("counter", "risk", "action")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def seed_from(*parts: object) -> int:
    raw = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "little") & 0xFFFFFFFF


def load_validation(cell: str) -> dict[str, np.ndarray]:
    files = sorted((RUN / "raw" / "validation").glob(f"{cell}_*.npz"))
    merged: dict[str, list[np.ndarray]] = {}
    for path in files:
        sidecar = path.with_suffix(path.suffix + ".sha256")
        if sidecar.read_text(encoding="ascii").strip() != sha256(path):
            raise AssertionError(f"raw validation hash mismatch: {path}")
        with np.load(path, allow_pickle=False) as archive:
            for key in archive.files:
                merged.setdefault(key, []).append(np.array(archive[key]))
    output: dict[str, np.ndarray] = {}
    for key, values in merged.items():
        if key == "pair_indices":
            output[key] = values[0]
        elif key.startswith("max_"):
            output[key] = np.asarray(max(float(value) for value in values))
        else:
            output[key] = np.concatenate(values, axis=0)
    return output


def relabel_matrix(matrix: np.ndarray, permutation: tuple[int, ...]) -> np.ndarray:
    relabeled = np.array(matrix, copy=True)
    for target, source in enumerate(permutation):
        relabeled[:, 4 * target : 4 * target + 4] = matrix[:, 4 * source : 4 * source + 4]
    return relabeled


def exhaustive_relabel_diagnostics(cfg: dict[str, object]) -> dict[str, object]:
    summaries: dict[str, object] = {}
    global_max = {"ratio": -np.inf, "key": None}
    checkpoint_indices = [cfg["observed_checkpoints"].index(value) for value in cfg["primary_checkpoints"]]
    for cell, cell_cfg in cfg["cells"].items():
        n_components = int(cell_cfg["n_comp"])
        all_permutations = list(permutations(range(n_components)))
        validation = load_validation(cell)
        model = joblib.load(RUN / f"models/risk_{cell}.joblib")
        for local_index, checkpoint in enumerate(cfg["primary_checkpoints"]):
            observed_index = checkpoint_indices[local_index]
            populations = (
                (
                    "observed",
                    validation["features_obs"][:, observed_index, :],
                    validation["c0_obs"][:, observed_index],
                ),
                (
                    "noop_successor",
                    validation["succ_n_features"][:, local_index, :],
                    validation["succ_n_targets"][:, local_index],
                ),
                (
                    "repair_successor",
                    validation["succ_r_features"][:, local_index, :, :].reshape(
                        -1, validation["features_obs"].shape[-1]
                    ),
                    validation["succ_r_targets"][:, local_index, :].reshape(-1),
                ),
            )
            for population, features, targets in populations:
                stacked = np.concatenate(
                    [relabel_matrix(features, permutation) for permutation in all_permutations], axis=0
                )
                predictions = model.predict(stacked).reshape(len(all_permutations), len(features))
                target_range = float(np.max(targets) - np.min(targets))
                max_spread = float(np.max(np.ptp(predictions, axis=0)))
                ratio = max_spread / target_range
                key = f"{cell}:{population}_{checkpoint}"
                summaries[key] = {
                    "permutations": len(all_permutations),
                    "rows": len(features),
                    "target_range": target_range,
                    "maximum_prediction_spread": max_spread,
                    "maximum_spread_over_target_range": ratio,
                }
                if ratio > global_max["ratio"]:
                    global_max = {"ratio": ratio, "key": key}
    return {"per_population": summaries, "global_maximum": global_max}


def paired_contrast_diagnostics(cfg: dict[str, object]) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    summaries: dict[str, object] = {}
    centered: dict[str, np.ndarray] = {}
    for cell in cfg["cells"]:
        with np.load(RUN / f"processed/validation_{cell}.npz", allow_pickle=False) as archive:
            signed = np.asarray(archive["cost_signed"], dtype=float)
            for comparator in COMPARATORS:
                key = f"{cell}:{comparator}"
                difference = np.asarray(archive[f"cost_{comparator}"] - signed, dtype=float)
                centered[key] = difference - np.mean(difference)
                summaries[key] = {
                    "roots": len(difference),
                    "exact_zero_count": int(np.sum(difference == 0.0)),
                    "within_1e_9_zero_count": int(np.sum(np.abs(difference) <= 1e-9)),
                    "full_sample_sd": float(np.std(difference, ddof=1)),
                }
    exact_counts = [int(value["exact_zero_count"]) for value in summaries.values()]
    return {
        "per_contrast": summaries,
        "exact_zero_count_min": min(exact_counts),
        "exact_zero_count_max": max(exact_counts),
    }, centered


def fixed_full_sd_bootstrap(cfg: dict[str, object], centered: dict[str, np.ndarray]) -> dict[str, object]:
    replicates = int(cfg["bootstrap_replicates"])
    block_size = int(cfg["bootstrap_block"])
    full_sds = {key: float(np.std(values, ddof=1)) for key, values in centered.items()}
    maxima = np.empty(replicates, dtype=float)
    for block_start in range(0, replicates, block_size):
        block_stop = min(block_start + block_size, replicates)
        width = block_stop - block_start
        block_maximum = np.zeros(width, dtype=float)
        for cell in cfg["cells"]:
            n_roots = len(centered[f"{cell}:counter"])
            indices = np.empty((width, n_roots), dtype=np.int64)
            for offset, replicate in enumerate(range(block_start, block_stop)):
                indices[offset] = np.random.default_rng(
                    seed_from(cfg["namespaces"]["bootstrap"], "cal1_precision", replicate, cell)
                ).integers(0, n_roots, n_roots)
            for comparator in COMPARATORS:
                key = f"{cell}:{comparator}"
                sample_mean = np.mean(centered[key][indices], axis=1)
                statistic = np.abs(sample_mean) / (full_sds[key] / np.sqrt(n_roots))
                block_maximum = np.maximum(block_maximum, statistic)
        maxima[block_start:block_stop] = block_maximum
    return {
        "bootstrap_replicates": replicates,
        "critical_q95": float(np.quantile(maxima, 0.95)),
        "maximum": float(np.max(maxima)),
        "scaling": "fixed full-sample SD max-|Z| sensitivity diagnostic",
    }


def main() -> int:
    cfg_path = RUN / "config.lock.json"
    reconstruction_path = RUN / "metrics" / "independent_reconstruction.json"
    replay_path = RUN / "metrics" / "independent_bootstrap_replay.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    paired, centered = paired_contrast_diagnostics(cfg)
    result = {
        "schema_version": 1,
        "operation_id": "f08-round-a-evidence-closure-20260831",
        "date_time": "2026-08-31 00:40 +03:00",
        "evaluation_instantiated": False,
        "inputs": {
            "config.lock.json": sha256(cfg_path),
            "metrics/independent_reconstruction.json": sha256(reconstruction_path),
            "metrics/independent_bootstrap_replay.json": sha256(replay_path),
            **{
                f"models/risk_{cell}.joblib": sha256(RUN / f"models/risk_{cell}.joblib")
                for cell in cfg["cells"]
            },
            **{
                f"processed/validation_{cell}.npz": sha256(RUN / f"processed/validation_{cell}.npz")
                for cell in cfg["cells"]
            },
        },
        "paired_contrasts": paired,
        "fixed_full_sd_bootstrap": fixed_full_sd_bootstrap(cfg, centered),
        "exhaustive_component_relabeling": exhaustive_relabel_diagnostics(cfg),
    }
    output = RUN / "metrics" / "independent_diagnostics.json"
    output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(output),
                "exact_zero_range": [
                    paired["exact_zero_count_min"],
                    paired["exact_zero_count_max"],
                ],
                "fixed_full_sd_q95": result["fixed_full_sd_bootstrap"]["critical_q95"],
                "maximum_relabel_ratio": result["exhaustive_component_relabeling"]["global_maximum"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
