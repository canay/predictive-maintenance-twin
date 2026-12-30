#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


RUN = Path(__file__).resolve().parents[1]


def seed_from(*parts: object) -> int:
    raw = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "little") & 0xFFFFFFFF


def main() -> int:
    cfg = json.loads((RUN / "config.lock.json").read_text(encoding="utf-8"))
    comparators = ("counter", "risk", "action")
    centered: dict[str, np.ndarray] = {}
    for cell in cfg["cells"]:
        with np.load(RUN / f"processed/validation_{cell}.npz", allow_pickle=False) as z:
            signed = np.asarray(z["cost_signed"], dtype=float)
            for comp in comparators:
                d = np.asarray(z[f"cost_{comp}"], dtype=float) - signed
                centered[f"{cell}:{comp}"] = d - np.mean(d)

    reps = int(cfg["bootstrap_replicates"])
    block = int(cfg["bootstrap_block"])
    per_key = {key: np.empty(reps, dtype=float) for key in centered}
    replay_max = np.empty(reps, dtype=float)
    stored_max = np.empty(reps, dtype=float)
    min_positive_denom = {key: float("inf") for key in centered}
    denom_le = {key: {"1e-15": 0, "1e-12": 0, "1e-9": 0, "1e-6": 0} for key in centered}

    for bstart in range(0, reps, block):
        bstop = min(bstart + block, reps)
        width = bstop - bstart
        block_max = np.zeros(width, dtype=float)
        for cell in cfg["cells"]:
            n = len(centered[f"{cell}:counter"])
            indices = np.empty((width, n), dtype=np.int64)
            for off, r in enumerate(range(bstart, bstop)):
                indices[off] = np.random.default_rng(
                    seed_from(cfg["namespaces"]["bootstrap"], "cal1_precision", r, cell)
                ).integers(0, n, n)
            for comp in comparators:
                key = f"{cell}:{comp}"
                sample = centered[key][indices]
                denom = np.std(sample, axis=1, ddof=1) / np.sqrt(n)
                numer = np.mean(sample, axis=1)
                stat = np.divide(
                    np.abs(numer), denom, out=np.zeros_like(numer), where=denom > 1e-15
                )
                per_key[key][bstart:bstop] = stat
                block_max = np.maximum(block_max, stat)
                positive = denom[denom > 0]
                if positive.size:
                    min_positive_denom[key] = min(min_positive_denom[key], float(np.min(positive)))
                for label, threshold in (("1e-15", 1e-15), ("1e-12", 1e-12), ("1e-9", 1e-9), ("1e-6", 1e-6)):
                    denom_le[key][label] += int(np.sum(denom <= threshold))
        replay_max[bstart:bstop] = block_max
        stored_path = RUN / f"bootstrap/cal1_precision/block_{bstart:06d}_{bstop:06d}.npz"
        with np.load(stored_path, allow_pickle=False) as z:
            stored_max[bstart:bstop] = z["max_stats"]

    quantiles = (0.5, 0.9, 0.95, 0.99, 0.999, 1.0)
    per_key_summary = {}
    for key, values in per_key.items():
        per_key_summary[key] = {
            "quantiles": {str(q): float(np.quantile(values, q)) for q in quantiles},
            "max": float(np.max(values)),
            "count_gt_10": int(np.sum(values > 10)),
            "count_gt_100": int(np.sum(values > 100)),
            "min_positive_denom": min_positive_denom[key],
            "denom_le": denom_le[key],
        }
    argmax = np.argmax(np.stack([per_key[k] for k in per_key], axis=1), axis=1)
    keys = list(per_key)
    drivers = {key: int(np.sum(argmax == i)) for i, key in enumerate(keys)}
    result = {
        "status": "PASS" if np.array_equal(replay_max, stored_max) else "FAIL",
        "stored_replay_bitwise_equal": bool(np.array_equal(replay_max, stored_max)),
        "max_abs_diff": float(np.max(np.abs(replay_max - stored_max))),
        "replay_quantiles": {str(q): float(np.quantile(replay_max, q)) for q in quantiles},
        "driver_counts": drivers,
        "per_key": per_key_summary,
        "bootstrap_replicates": reps,
        "interpretation": "Replay validates implementation identity only; extreme near-degenerate studentization remains a statistical-design issue for adjudication.",
    }
    out = RUN / "metrics/independent_bootstrap_replay.json"
    out.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({
        "status": result["status"],
        "q95": result["replay_quantiles"]["0.95"],
        "max": result["replay_quantiles"]["1.0"],
        "top_drivers": sorted(drivers.items(), key=lambda x: x[1], reverse=True)[:4],
    }))
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
