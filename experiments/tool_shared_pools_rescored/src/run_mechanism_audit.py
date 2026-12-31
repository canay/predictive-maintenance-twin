#!/usr/bin/env python3
"""Frozen E5 mechanism-corrected outcome reevaluation (registry-26)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import norm, t, wilcoxon


SCRIPT = Path(__file__).resolve()
RUN = SCRIPT.parents[1]
ROOT = SCRIPT.parents[3]
E5 = ROOT / "experiments/tool_shared_pools"
REG25 = ROOT / "experiments/tool_equivalence_audit"
MODES = ["TWF", "OSF", "HDF", "PWF", "RNF"]
TARGET = {"TWF", "OSF"}
INC_BY_TYPE = np.asarray([2.0, 3.0, 5.0])
OSF_THR = np.asarray([11000.0, 12000.0, 13000.0])
TWF_LO, TWF_HI = 200.0, 240.0
CP, CD_RATE, DP, DC = 1.0, 0.05, 2.0, 10.0


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="microseconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def atomic_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"refusing empty CSV {path}")
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def verify_locked(config: dict[str, Any]) -> list[dict[str, Any]]:
    inputs: list[dict[str, Any]] = []
    for item in config["locked_inputs"]:
        path = ROOT / item["path"]
        if not path.is_file():
            raise RuntimeError(f"missing locked input {item['path']}")
        actual_hash, actual_bytes = sha256(path), path.stat().st_size
        if actual_hash != item["sha256"] or actual_bytes != int(item["bytes"]):
            raise RuntimeError(f"locked input mismatch {item['path']}")
        inputs.append({"path": item["path"], "sha256": actual_hash, "bytes": actual_bytes})

    script_expected = config["script_sha256"]
    if sha256(SCRIPT) != script_expected:
        raise RuntimeError("script hash mismatch")

    e5_manifest = load_json(E5 / "run_manifest.json")
    bound = {item["path"]: item for item in e5_manifest["outputs"]}
    seeds = list(config["validation_seeds"]) + list(config["evaluation_seeds"])
    for seed in seeds:
        kind = "validation" if seed in config["validation_seeds"] else "evaluation"
        for leaf in ("pools", "masks"):
            rel = f"experiments/tool_shared_pools/raw/{leaf}/{kind}_{seed}.npz"
            item = bound.get(rel)
            path = ROOT / rel
            if item is None or not path.is_file():
                raise RuntimeError(f"manifest-unbound binary input {rel}")
            actual_hash, actual_bytes = sha256(path), path.stat().st_size
            if actual_hash != item["sha256"] or actual_bytes != int(item["bytes"]):
                raise RuntimeError(f"binary input mismatch {rel}")
            inputs.append({"path": rel, "sha256": actual_hash, "bytes": actual_bytes})
    return inputs


def pool_paths(seed: int, kind: str) -> tuple[Path, Path]:
    return (E5 / f"raw/pools/{kind}_{seed}.npz", E5 / f"raw/masks/{kind}_{seed}.npz")


def structural_check_pool(path: Path) -> dict[str, Any]:
    z = np.load(path, allow_pickle=False)
    required = {"X", "rul", "eid", "modes", "wtwf", "Ts"}
    if not required.issubset(z.files):
        raise RuntimeError(f"pool schema missing {path}")
    x = z["X"].astype(float)
    eid = z["eid"].astype(int)
    modes = z["modes"].astype(str)
    bounds = np.searchsorted(eid, np.arange(len(modes) + 1))
    violations = {"type_increment": 0, "twf_support": 0, "preterminal_rule": 0,
                  "terminal_rule": 0, "watchdog_censor": 0}
    c = 2 * np.pi / 60.0
    counts = {mode: int(np.sum(modes == mode)) for mode in MODES}
    for episode, mode in enumerate(modes):
        start, end = int(bounds[episode]), int(bounds[episode + 1])
        rows = x[start:end]
        machine_type = int(rows[0, 0])
        if np.any(rows[:, 0] != machine_type):
            violations["type_increment"] += 1
        increments = np.diff(np.r_[0.0, rows[:, 5]])
        violations["type_increment"] += int(np.sum(~np.isclose(increments, INC_BY_TYPE[machine_type])))
        twf = float(z["wtwf"][episode])
        if not (TWF_LO <= twf < TWF_HI):
            violations["twf_support"] += 1

        def deterministic(row: np.ndarray) -> tuple[bool, bool, bool, bool]:
            wear, torque, rpm = row[5], row[4], row[3]
            delta_t = row[2] - row[1]
            return (wear >= twf, wear * torque > OSF_THR[machine_type],
                    delta_t < 8.6 and rpm < 1380,
                    torque * rpm * c < 3500 or torque * rpm * c > 9000)

        for row in rows[:-1]:
            if any(deterministic(row)):
                violations["preterminal_rule"] += 1
        terminal = deterministic(rows[-1])
        expected = "TWF" if terminal[0] else "OSF" if terminal[1] else "HDF" if terminal[2] else "PWF" if terminal[3] else "RNF"
        if mode == "CENSOR":
            violations["watchdog_censor"] += 1
        elif mode != expected:
            violations["terminal_rule"] += 1
    return {"path": str(path.relative_to(ROOT)).replace("\\", "/"), "episodes": len(modes),
            "cycles": len(x), "mode_counts": counts, "violations": violations}


def run_structural_checks(config: dict[str, Any]) -> dict[str, Any]:
    rows = []
    totals = {key: 0 for key in ["type_increment", "twf_support", "preterminal_rule", "terminal_rule", "watchdog_censor"]}
    mode_totals = {mode: 0 for mode in MODES}
    for seed in list(config["validation_seeds"]) + list(config["evaluation_seeds"]):
        kind = "validation" if seed in config["validation_seeds"] else "evaluation"
        result = structural_check_pool(pool_paths(int(seed), kind)[0])
        rows.append(result)
        for key, value in result["violations"].items():
            totals[key] += int(value)
        if kind == "evaluation":
            for mode, value in result["mode_counts"].items():
                mode_totals[mode] += int(value)
        mask = np.load(pool_paths(int(seed), kind)[1], allow_pickle=False)
        if not {"rul", "cand", "masks", "config_ids"}.issubset(mask.files):
            raise RuntimeError("mask schema missing")
        if mask["masks"].shape != (31, len(mask["cand"])) or len(mask["rul"]) != result["cycles"]:
            raise RuntimeError("mask cardinality mismatch")
    if any(totals.values()):
        raise RuntimeError(f"structural gate failed {totals}")
    return {"pool_count": len(rows), "violations": totals, "evaluation_mode_counts": mode_totals,
            "evaluation_target_share": (mode_totals["TWF"] + mode_totals["OSF"]) / sum(mode_totals.values()),
            "pools": rows}


def gate_vector(mask: Any, config_id: str) -> np.ndarray:
    config_ids = mask["config_ids"].astype(str).tolist()
    try:
        index = config_ids.index(config_id)
    except ValueError as exc:
        raise RuntimeError(f"unknown config {config_id}") from exc
    full = np.zeros(len(mask["rul"]), dtype=bool)
    full[mask["cand"].astype(int)] = mask["masks"][index].astype(bool)
    return full


def evaluate(z: Any, mask: Any, h: int, ratio: int, gate: np.ndarray | None, spec: str) -> dict[str, Any]:
    rul = mask["rul"].astype(float)
    action_mask = rul <= int(h)
    if gate is not None:
        action_mask &= gate
    eid = z["eid"].astype(int)
    modes = z["modes"].astype(str)
    bounds = np.searchsorted(eid, np.arange(len(modes) + 1))
    aggregate = {"cost_num": 0.0, "op": 0.0, "down": 0.0, "prev": 0, "fail": 0,
                 "leads": [], "actions_by_mode": {mode: 0 for mode in MODES},
                 "suppressed_by_mode": {mode: 0 for mode in MODES},
                 "mode": {mode: {"episodes": 0, "cost_num": 0.0, "op": 0.0, "down": 0.0,
                                  "prev": 0, "fail": 0, "excess": 0.0} for mode in MODES}}
    for episode, mode in enumerate(modes):
        start, end = int(bounds[episode]), int(bounds[episode + 1])
        length = end - start
        indices = np.flatnonzero(action_mask[start:end][:length - 1])
        actions: list[int] = []
        suppressed = 0
        target_set = TARGET if spec != "S4_TWF_ONLY" else {"TWF"}
        if len(indices):
            if spec in {"S2_ORACLE_TARGET_ELIGIBILITY", "S4_TWF_ONLY"} and mode not in target_set:
                suppressed = 1
            elif spec == "S3_REPEATED_WASTED_ACTION_STRESS" and mode not in TARGET:
                actions = [int(value) for value in indices]
            else:
                actions = [int(indices[0])]

        prev = len(actions)
        fail = 1
        op = float(length)
        down = DC
        leads: list[float] = []
        if actions:
            leads = [float(length - 1 - value) for value in actions]
            if spec == "LEGACY":
                first = actions[0]
                machine_type = int(z["X"][start, 0])
                legacy_lead = float((float(z["wtwf"][episode]) - float(z["X"][start + first, 5])) / INC_BY_TYPE[machine_type])
                leads = [legacy_lead]
                prev, fail, op, down = 1, 0, float(first + 1), DP
            elif mode in target_set:
                prev, fail, op, down = 1, 0, float(actions[0] + 1), DP
                leads = leads[:1]
            else:
                fail, op, down = 1, float(length), DC + DP * prev
        if suppressed:
            aggregate["suppressed_by_mode"][mode] += suppressed
        aggregate["actions_by_mode"][mode] += prev
        cost_num = CP * prev + ratio * CP * fail + CD_RATE * down
        excess = float(sum(max(value - 15.0, 0.0) for value in leads))
        aggregate["cost_num"] += cost_num
        aggregate["op"] += op
        aggregate["down"] += down
        aggregate["prev"] += prev
        aggregate["fail"] += fail
        aggregate["leads"].extend(leads)
        mode_row = aggregate["mode"][mode]
        mode_row["episodes"] += 1
        mode_row["cost_num"] += cost_num
        mode_row["op"] += op
        mode_row["down"] += down
        mode_row["prev"] += prev
        mode_row["fail"] += fail
        mode_row["excess"] += excess
    if aggregate["op"] <= 0:
        raise RuntimeError("invalid operating denominator")
    values = {
        "cost_rate": aggregate["cost_num"] / aggregate["op"],
        "excess15_per_op": sum(max(value - 15.0, 0.0) for value in aggregate["leads"]) / aggregate["op"],
        "availability": aggregate["op"] / (aggregate["op"] + aggregate["down"]),
        "n_prev": aggregate["prev"], "n_fail": aggregate["fail"],
        "mean_rem": float(np.mean(aggregate["leads"])) if aggregate["leads"] else 0.0,
        "actions_by_mode": aggregate["actions_by_mode"],
        "suppressed_by_mode": aggregate["suppressed_by_mode"],
        "mode_summary": aggregate["mode"],
    }
    for key in ["cost_rate", "excess15_per_op", "availability", "mean_rem"]:
        if not math.isfinite(float(values[key])):
            raise RuntimeError(f"nonfinite metric {key}")
    return values


def flatten_metrics(prefix: str, values: dict[str, Any], diagnostics: bool = False) -> dict[str, Any]:
    out = {f"{prefix}_{key}": values[key] for key in
           ["cost_rate", "excess15_per_op", "availability", "n_prev", "n_fail", "mean_rem"]}
    if diagnostics:
        for mode in MODES:
            out[f"{prefix}_actions_{mode}"] = values["actions_by_mode"][mode]
            out[f"{prefix}_suppressed_{mode}"] = values["suppressed_by_mode"][mode]
    return out


def legacy_reconstruction(config: dict[str, Any]) -> dict[str, Any]:
    rows = read_csv(E5 / "processed/family_evaluation_rows.csv")
    if len(rows) != int(config["expected_evaluation_rows"]):
        raise RuntimeError("legacy row cardinality mismatch")
    numeric = ["cost_rate", "excess15_per_op", "availability", "n_prev", "n_fail", "mean_rem"]
    max_diff = {f"{arm}_{metric}": 0.0 for arm in ["gate", "ungated", "matched"] for metric in numeric}
    mismatches = []
    by_seed: dict[int, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_seed[int(row["evaluation_seed"])].append(row)
    for seed, selected_rows in sorted(by_seed.items()):
        pool_path, mask_path = pool_paths(seed, "evaluation")
        z, mask = np.load(pool_path, allow_pickle=False), np.load(mask_path, allow_pickle=False)
        gates: dict[str, np.ndarray] = {}
        cache: dict[tuple[int, int], dict[str, Any]] = {}
        for row in selected_rows:
            config_id, ratio = row["config_id"], int(row["ratio"])
            if config_id not in gates:
                gates[config_id] = gate_vector(mask, config_id)
            calculated = {
                "gate": evaluate(z, mask, int(row["h"]), ratio, gates[config_id], "LEGACY"),
                "ungated": cache.setdefault((ratio, int(row["ungated_h"])), evaluate(z, mask, int(row["ungated_h"]), ratio, None, "LEGACY")),
                "matched": cache.setdefault((ratio, int(row["matched_h"])), evaluate(z, mask, int(row["matched_h"]), ratio, None, "LEGACY")),
            }
            for arm in ["gate", "ungated", "matched"]:
                for metric in numeric:
                    expected = float(row[f"{arm}_{metric}"])
                    actual = float(calculated[arm][metric])
                    difference = abs(actual - expected)
                    max_diff[f"{arm}_{metric}"] = max(max_diff[f"{arm}_{metric}"], difference)
                    tolerance = 0.0 if metric in {"n_prev", "n_fail"} else float(config["legacy_tolerance"])
                    if difference > tolerance and len(mismatches) < 25:
                        mismatches.append({"seed": seed, "family": row["family"], "ratio": ratio,
                                           "arm": arm, "metric": metric, "expected": expected,
                                           "actual": actual, "difference": difference})
    if mismatches:
        raise RuntimeError(f"legacy reconstruction failed {mismatches[:3]}")
    return {"status": "PASS", "row_count": len(rows), "max_abs_difference": max_diff,
            "tolerance": config["legacy_tolerance"]}


def holm(values: list[float]) -> list[float]:
    order = np.argsort(values)
    adjusted = np.empty(len(values), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(values) - rank) * float(values[index]))
        adjusted[index] = min(running, 1.0)
    return adjusted.tolist()


def bootstrap(matrix: np.ndarray, config: dict[str, Any]) -> dict[str, Any]:
    n, _ = matrix.shape
    observed_mean = np.mean(matrix, axis=0)
    observed_se = np.std(matrix, axis=0, ddof=1) / math.sqrt(n)
    if np.any(~np.isfinite(observed_se)) or np.any(observed_se <= 0):
        raise RuntimeError("invalid observed studentization")
    replicates = int(config["bootstrap_replicates"])
    rng = np.random.Generator(np.random.PCG64(int(config["bootstrap_root_key"])))
    max_positive = np.empty(replicates)
    max_negative = np.empty(replicates)
    max_absolute = np.empty(replicates)
    cursor = 0
    while cursor < replicates:
        size = min(int(config["bootstrap_chunk"]), replicates - cursor)
        indices = rng.integers(0, n, size=(size, n), endpoint=False)
        sample = matrix[indices]
        means = np.mean(sample, axis=1)
        ses = np.std(sample, axis=1, ddof=1) / math.sqrt(n)
        if np.any(~np.isfinite(ses)) or np.any(ses <= 0):
            raise RuntimeError("invalid bootstrap studentization")
        standardized = (means - observed_mean[None, :]) / ses
        max_positive[cursor:cursor + size] = np.max(standardized, axis=1)
        max_negative[cursor:cursor + size] = np.max(-standardized, axis=1)
        max_absolute[cursor:cursor + size] = np.max(np.abs(standardized), axis=1)
        cursor += size
    alpha = float(config["alpha"])
    half = int(config["bootstrap_half_replicates"])
    result = {"replicates": replicates}
    for name, values in [("upper", max_positive), ("lower", max_negative), ("two_sided", max_absolute)]:
        critical = float(np.quantile(values, 1.0 - alpha))
        first = float(np.quantile(values[:half], 1.0 - alpha))
        result[f"q_{name}"] = critical
        result[f"q_{name}_first_half"] = first
        result[f"q_{name}_drift"] = abs(critical - first)
    if max(result["q_upper_drift"], result["q_lower_drift"], result["q_two_sided_drift"]) > float(config["critical_value_drift_max"]):
        raise RuntimeError("bootstrap critical drift failed")
    result["observed_mean"] = observed_mean
    result["observed_se"] = observed_se
    return result


def analyze_primary(rows: list[dict[str, Any]], config: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    families = list(config["families"])
    ratios = list(config["headline_ratios"])
    comparators = list(config["comparators"])
    contrast_defs = [{"family": family, "ratio": ratio, "comparator": comparator,
                      "contrast_id": f"{family}__r{ratio}__{comparator}"}
                     for family in families for ratio in ratios for comparator in comparators]
    tests = []
    matrices: dict[str, list[float]] = {definition["contrast_id"]: [] for definition in contrast_defs}
    pool_seeds = list(config["evaluation_seeds"])
    for definition in contrast_defs:
        family, ratio, comparator = definition["family"], definition["ratio"], definition["comparator"]
        cost_diffs, burden_diffs = [], []
        for seed in pool_seeds:
            selected = [row for row in rows if row["family"] == family and int(row["ratio"]) == ratio and int(row["evaluation_seed"]) == seed]
            if len(selected) != int(config["validation_selections_per_pool"]):
                raise RuntimeError("within-pool row cardinality mismatch")
            gate_cost = float(np.mean([row["gate_cost_rate"] for row in selected]))
            comp_cost = float(np.mean([row[f"{comparator}_cost_rate"] for row in selected]))
            gate_burden = float(np.mean([row["gate_excess15_per_op"] for row in selected]))
            comp_burden = float(np.mean([row[f"{comparator}_excess15_per_op"] for row in selected]))
            cost_diffs.append(gate_cost - comp_cost)
            burden_diffs.append(gate_burden - comp_burden)
            matrices[definition["contrast_id"]].append((comp_cost - gate_cost) / comp_cost)
        for metric, differences in [("cost_rate", cost_diffs), ("excess15_per_op", burden_diffs)]:
            array = np.asarray(differences, dtype=float)
            if np.allclose(array, 0):
                statistic, pvalue = 0.0, 1.0
            else:
                test = wilcoxon(array, alternative="two-sided", method="auto")
                statistic, pvalue = float(test.statistic), float(test.pvalue)
            tests.append({**definition, "metric": metric, "mean_diff_gate_minus_comparator": float(np.mean(array)),
                          "wilcoxon_stat": statistic, "p_unadjusted": pvalue})
    for row, adjusted in zip(tests, holm([row["p_unadjusted"] for row in tests])):
        row["p_holm_48"] = adjusted

    family_pass = {family: [] for family in families}
    ratio_summaries = []
    for family in families:
        for ratio in ratios:
            selected = [row for row in rows if row["family"] == family and int(row["ratio"]) == ratio]
            means = {arm: {metric: float(np.mean([row[f"{arm}_{metric}"] for row in selected]))
                           for metric in ["cost_rate", "excess15_per_op"]}
                     for arm in ["gate", "ungated", "matched"]}
            cost_significant = all(next(item for item in tests if item["family"] == family and item["ratio"] == ratio
                                            and item["comparator"] == comparator and item["metric"] == "cost_rate")["p_holm_48"] < 0.05
                                   for comparator in comparators)
            passed = bool(means["gate"]["cost_rate"] < means["ungated"]["cost_rate"]
                          and means["gate"]["cost_rate"] < means["matched"]["cost_rate"]
                          and means["gate"]["excess15_per_op"] <= means["ungated"]["excess15_per_op"]
                          and means["gate"]["excess15_per_op"] <= means["matched"]["excess15_per_op"]
                          and cost_significant)
            family_pass[family].append(passed)
            ratio_summaries.append({"family": family, "ratio": ratio, "means": means,
                                    "cost_significant_both_comparators": cost_significant,
                                    "headline_ratio_success": passed})
    family_pass_counts = {family: int(sum(flags)) for family, flags in family_pass.items()}
    successful_families = [family for family, count in family_pass_counts.items() if count >= 2]

    matrix = np.column_stack([np.asarray(matrices[definition["contrast_id"]], dtype=float) for definition in contrast_defs])
    boot = bootstrap(matrix, config)
    means, ses = boot.pop("observed_mean"), boot.pop("observed_se")
    delta = float(config["delta_relative"])
    contrast_rows = []
    for index, definition in enumerate(contrast_defs):
        upper = float(means[index] + boot["q_upper"] * ses[index])
        lower = float(means[index] - boot["q_lower"] * ses[index])
        two_low = float(means[index] - boot["q_two_sided"] * ses[index])
        two_high = float(means[index] + boot["q_two_sided"] * ses[index])
        contrast_rows.append({**definition, "pool_count": len(pool_seeds),
                              "relative_benefit_mean": float(means[index]), "relative_benefit_se": float(ses[index]),
                              "simultaneous_upper_95": upper, "simultaneous_lower_95": lower,
                              "simultaneous_two_sided_95_low": two_low,
                              "simultaneous_two_sided_95_high": two_high,
                              "practical_5pct_benefit_excluded": upper < delta,
                              "positive_direction_simultaneous": two_low > 0.0})
    any_positive = any(row["positive_direction_simultaneous"] for row in contrast_rows)
    all_excluded = all(row["practical_5pct_benefit_excluded"] for row in contrast_rows)
    if successful_families or any_positive:
        verdict = "G_B_OLD_NEGATIVE_INVALIDATED"
    elif not successful_families and all_excluded:
        verdict = "G_A_NEGATIVE_MECHANISM_VALIDATED"
    else:
        verdict = "G_C_ESTIMAND_INVALIDATED_INCONCLUSIVE"
    decision = {"schema_version": 1, "run_id": config["run_id"], "verdict": verdict,
                "successful_families": successful_families, "family_headline_pass_counts": family_pass_counts,
                "all_24_practical_5pct_benefits_excluded": all_excluded,
                "any_simultaneous_positive_direction": any_positive,
                "old_positive_claim_not_authorized": True, "new_untouched_confirmation_required_if_g_b": verdict == "G_B_OLD_NEGATIVE_INVALIDATED",
                "new_simulation_training_shap_or_selection": False}
    metrics = {"schema_version": 1, "run_id": config["run_id"], "paired_pool_count": len(pool_seeds),
               "validation_selections_averaged_per_pool": config["validation_selections_per_pool"],
               "contrast_count": len(contrast_defs), "delta_relative": delta, "bootstrap": boot,
               "ratio_summaries": ratio_summaries, "contrasts": contrast_rows,
               "family_headline_pass_counts": family_pass_counts, "successful_families": successful_families}
    return metrics, decision, tests


def standardized_rate(mode_summary: dict[str, Any], weights: dict[str, float]) -> tuple[float, float]:
    cost, op, excess = 0.0, 0.0, 0.0
    for mode in MODES:
        row = mode_summary[mode]
        episodes = int(row["episodes"])
        if episodes <= 0:
            raise RuntimeError(f"missing mode for standardization {mode}")
        weight = float(weights[mode])
        cost += weight * float(row["cost_num"]) / episodes
        op += weight * float(row["op"]) / episodes
        excess += weight * float(row["excess"]) / episodes
    return cost / op, excess / op


def target_share_weights(observed: dict[str, float], target_share: float) -> dict[str, float]:
    current_target = observed["TWF"] + observed["OSF"]
    current_other = 1.0 - current_target
    return {mode: (observed[mode] / current_target * target_share if mode in TARGET
                   else observed[mode] / current_other * (1.0 - target_share)) for mode in MODES}


def run_reevaluation(config: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    original = read_csv(E5 / "processed/family_evaluation_rows.csv")
    by_seed: dict[int, list[dict[str, str]]] = defaultdict(list)
    for row in original:
        by_seed[int(row["evaluation_seed"])].append(row)
    primary_rows, sensitivity_rows, standardized_rows = [], [], []
    mode_counts = {mode: 0 for mode in MODES}
    observed_weights: dict[str, float] | None = None
    for seed, selected_rows in sorted(by_seed.items()):
        z = np.load(pool_paths(seed, "evaluation")[0], allow_pickle=False)
        mask = np.load(pool_paths(seed, "evaluation")[1], allow_pickle=False)
        for mode in MODES:
            mode_counts[mode] += int(np.sum(z["modes"].astype(str) == mode))
        gates: dict[str, np.ndarray] = {}
        for row in selected_rows:
            config_id, ratio = row["config_id"], int(row["ratio"])
            gates.setdefault(config_id, gate_vector(mask, config_id))
            identity = {"validation_seed": int(row["validation_seed"]), "evaluation_seed": seed,
                        "ratio": ratio, "family": row["family"], "config_id": config_id,
                        "h": int(row["h"]), "ungated_h": int(row["ungated_h"]),
                        "matched_h": int(row["matched_h"])}
            primary_values: dict[str, dict[str, Any]] = {}
            for arm, h, gate in [("gate", int(row["h"]), gates[config_id]),
                                 ("ungated", int(row["ungated_h"]), None),
                                 ("matched", int(row["matched_h"]), None)]:
                primary_values[arm] = evaluate(z, mask, h, ratio, gate, "S1_PRIMARY")
            primary = dict(identity)
            for arm, value in primary_values.items():
                primary.update(flatten_metrics(arm, value, diagnostics=True))
            primary["formerly_miscredited_non_target_actions_gate"] = sum(primary_values["gate"]["actions_by_mode"][mode] for mode in ["HDF", "PWF", "RNF"])
            primary["formerly_miscredited_non_target_actions_ungated"] = sum(primary_values["ungated"]["actions_by_mode"][mode] for mode in ["HDF", "PWF", "RNF"])
            primary["formerly_miscredited_non_target_actions_matched"] = sum(primary_values["matched"]["actions_by_mode"][mode] for mode in ["HDF", "PWF", "RNF"])
            primary_rows.append(primary)

            for spec in ["S2_ORACLE_TARGET_ELIGIBILITY", "S3_REPEATED_WASTED_ACTION_STRESS", "S4_TWF_ONLY"]:
                item = {**identity, "spec": spec}
                for arm, h, gate in [("gate", int(row["h"]), gates[config_id]),
                                     ("ungated", int(row["ungated_h"]), None),
                                     ("matched", int(row["matched_h"]), None)]:
                    item.update(flatten_metrics(arm, evaluate(z, mask, h, ratio, gate, spec), diagnostics=False))
                sensitivity_rows.append(item)

            if observed_weights is None:
                observed_weights = {mode: 0.0 for mode in MODES}
            pending = {"identity": identity, "values": primary_values}
            # Attach temporarily; converted after global evaluation-mode weights are known.
            standardized_rows.append(pending)  # type: ignore[arg-type]

    total = sum(mode_counts.values())
    observed = {mode: mode_counts[mode] / total for mode in MODES}
    scenarios = {
        "observed_e5": observed,
        "ai4i_label_implied": {mode: float(config["ai4i_label_implied_weights"][mode]) for mode in MODES},
        "target_share_0_35": target_share_weights(observed, 0.35),
        "target_share_0_50": target_share_weights(observed, 0.50),
    }
    converted = []
    for pending in standardized_rows:
        for scenario, weights in scenarios.items():
            row = {**pending["identity"], "scenario": scenario}
            for arm, values in pending["values"].items():
                cost, excess = standardized_rate(values["mode_summary"], weights)
                row[f"{arm}_cost_rate"] = cost
                row[f"{arm}_excess15_per_op"] = excess
            converted.append(row)
    diagnostics = {"evaluation_mode_counts": mode_counts, "evaluation_mode_weights": observed,
                   "evaluation_target_share": observed["TWF"] + observed["OSF"],
                   "standardization_weights": scenarios}
    return primary_rows, sensitivity_rows, converted, diagnostics


def descriptive_summaries(rows: list[dict[str, Any]], spec_key: str) -> list[dict[str, Any]]:
    output = []
    specs = sorted({str(row.get(spec_key, "S1_PRIMARY")) for row in rows})
    for spec in specs:
        subset = [row for row in rows if str(row.get(spec_key, "S1_PRIMARY")) == spec]
        for family in sorted({row["family"] for row in subset}):
            for ratio in sorted({int(row["ratio"]) for row in subset}):
                selected = [row for row in subset if row["family"] == family and int(row["ratio"]) == ratio]
                for comparator in ["ungated", "matched"]:
                    pool_benefits = []
                    for seed in sorted({int(row["evaluation_seed"]) for row in selected}):
                        pool = [row for row in selected if int(row["evaluation_seed"]) == seed]
                        gate_cost = float(np.mean([row["gate_cost_rate"] for row in pool]))
                        comp_cost = float(np.mean([row[f"{comparator}_cost_rate"] for row in pool]))
                        pool_benefits.append((comp_cost - gate_cost) / comp_cost)
                    output.append({"spec": spec, "family": family, "ratio": ratio, "comparator": comparator,
                                   "relative_benefit_mean": float(np.mean(pool_benefits)),
                                   "relative_benefit_min_pool": float(np.min(pool_benefits)),
                                   "relative_benefit_max_pool": float(np.max(pool_benefits))})
    return output


def smoke(config: dict[str, Any]) -> dict[str, Any]:
    verify_locked(config)
    seed = int(config["evaluation_seeds"][0])
    z = np.load(pool_paths(seed, "evaluation")[0], allow_pickle=False)
    mask = np.load(pool_paths(seed, "evaluation")[1], allow_pickle=False)
    rows = read_csv(E5 / "processed/family_evaluation_rows.csv")[:12]
    outputs = []
    for _ in range(2):
        result = []
        for row in rows:
            gate = gate_vector(mask, row["config_id"])
            result.append(evaluate(z, mask, int(row["h"]), int(row["ratio"]), gate, "S1_PRIMARY"))
        outputs.append(json.dumps(result, sort_keys=True, allow_nan=False))
    if outputs[0] != outputs[1]:
        raise RuntimeError("deterministic smoke mismatch")
    summary = {"status": "SMOKE_PASS", "seed": seed, "rows": len(rows),
               "double_run_sha256": hashlib.sha256(outputs[0].encode("utf-8")).hexdigest().upper()}
    atomic_json(RUN / "runtime/smoke.json", summary)
    return summary


def build_manifest(config: dict[str, Any], verified_inputs: list[dict[str, Any]], started: float, outputs: list[Path], verdict: str) -> None:
    inputs = list(verified_inputs)
    for path in [SCRIPT, RUN / "config.lock.json"]:
        inputs.append({"path": str(path.relative_to(ROOT)).replace("\\", "/"), "sha256": sha256(path), "bytes": path.stat().st_size})
    output_rows = [{"path": str(path.relative_to(ROOT)).replace("\\", "/"), "sha256": sha256(path), "bytes": path.stat().st_size} for path in outputs]
    atomic_json(RUN / "run_manifest.json", {"schema_version": 1, "run_id": config["run_id"],
                "operation_id": config["operation_id"], "generated_at": now_iso(),
                "elapsed_seconds": time.monotonic() - started, "authorization": "FROZEN_E5_MECHANISM_CORRECTION_ONLY",
                "new_simulation_training_shap_selection_or_threshold": False,
                "verdict": verdict, "inputs": inputs, "outputs": output_rows})


def verify_manifest() -> dict[str, Any]:
    manifest = load_json(RUN / "run_manifest.json")
    mismatches = []
    for item in manifest["inputs"] + manifest["outputs"]:
        path = ROOT / item["path"]
        if not path.is_file() or path.stat().st_size != int(item["bytes"]) or sha256(path) != item["sha256"]:
            mismatches.append(item["path"])
    return {"status": "PASS" if not mismatches else "FAIL", "input_count": len(manifest["inputs"]),
            "output_count": len(manifest["outputs"]), "mismatches": mismatches}


def run(config: dict[str, Any]) -> dict[str, Any]:
    if (RUN / "decision/mechanism_corrected_decision.json").exists():
        raise RuntimeError("immutable decision already exists")
    started = time.monotonic()
    verified_inputs = verify_locked(config)
    structural = run_structural_checks(config)
    reconstruction = legacy_reconstruction(config)
    primary, sensitivity, standardized, diagnostics = run_reevaluation(config)
    if len(primary) != int(config["expected_evaluation_rows"]):
        raise RuntimeError("primary row cardinality mismatch")
    metrics, decision, tests = analyze_primary(primary, config)
    metrics["structural_checks"] = structural
    metrics["legacy_reconstruction"] = reconstruction
    metrics["diagnostics"] = diagnostics
    metrics["sensitivity_contrasts"] = descriptive_summaries(sensitivity, "spec")
    metrics["mode_standardized_contrasts"] = descriptive_summaries(standardized, "scenario")
    decision["old_k2_and_registry25_disposition"] = ("MECHANISM_VALIDATED" if decision["verdict"] == "G_A_NEGATIVE_MECHANISM_VALIDATED" else "WITHDRAW_AS_SCIENTIFIC_VERDICTS")

    paths = [RUN / "processed/mechanism_corrected_evaluation_rows.csv",
             RUN / "processed/mechanism_sensitivity_rows.csv",
             RUN / "processed/mode_standardized_rows.csv",
             RUN / "processed/mechanism_corrected_tests.csv",
             RUN / "metrics/mechanism_corrected_metrics.json",
             RUN / "decision/mechanism_corrected_decision.json"]
    atomic_csv(paths[0], primary)
    atomic_csv(paths[1], sensitivity)
    atomic_csv(paths[2], standardized)
    atomic_csv(paths[3], tests)
    atomic_json(paths[4], metrics)
    atomic_json(paths[5], decision)
    build_manifest(config, verified_inputs, started, paths, decision["verdict"])
    verification = verify_manifest()
    if verification["status"] != "PASS":
        raise RuntimeError(f"manifest verification failed {verification}")
    status = {"status": "COMPLETED", "exit_code": 0, "run_id": config["run_id"],
              "ended_at": now_iso(), "elapsed_seconds": time.monotonic() - started,
              "verdict": decision["verdict"], "legacy_reconstruction": reconstruction["status"],
              "primary_rows": len(primary), "manifest_verification": verification}
    atomic_json(RUN / "run_status.json", status)
    return status


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--smoke", action="store_true")
    group.add_argument("--run", action="store_true")
    group.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    if config_path != (RUN / "config.lock.json").resolve():
        raise RuntimeError("noncanonical config path")
    config = load_json(config_path)
    if args.smoke:
        print(json.dumps(smoke(config), sort_keys=True))
    elif args.run:
        print(json.dumps(run(config), sort_keys=True))
    else:
        result = verify_manifest()
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result["status"] == "PASS" else 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
