#!/usr/bin/env python3
"""Preregistered E5 repaired-environment calibration and one-shot battery."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import scipy
import shap
import sklearn
from scipy import stats
from scipy.stats import wilcoxon
from sklearn.ensemble import HistGradientBoostingRegressor


SCRIPT = Path(__file__).resolve()
RUN = SCRIPT.parents[1]
ROOT = SCRIPT.parents[3]
CODE = ROOT / "code"
DATA = ROOT / "data"
DESIGN = ROOT / "MD" / "02_design" / "e5_preregistration.md"
PREV_SELECTION = ROOT / "experiments" / "study1_gate_selection" / "src" / "run_selection_audit.py"
PREV_FAMILIES = ROOT / "experiments" / "study1_gate_families" / "src" / "run_gate_families.py"
sys.path.insert(0, str(CODE))
from common import FEATS, load_ai4i  # noqa: E402


RUN_ID = "f08-registry-17"
CAL_SEEDS = list(range(250825600, 250825610))
TRAIN_SEEDS = list(range(250826100, 250826105))
VAL_SEEDS = list(range(250826200, 250826205))
EVAL_SEEDS = list(range(250826300, 250826315))
RATIOS = [2, 5, 10, 20]
HEADLINE = [5, 10, 20]
H_SELECT = [2, 3, 5, 8, 12, 16, 20, 24, 32, 40]
H_MATCH = list(range(61))
INC_BY_TYPE = np.asarray([2.0, 3.0, 5.0])
OSF_THR = np.asarray([11000.0, 12000.0, 13000.0])
TWF_LO, TWF_HI = 200.0, 240.0
MAX_CYCLES_WATCHDOG = 2000
CP, CD_RATE, DP, DC = 1.0, 0.05, 2.0, 10.0
PER_UNIT_TIMEOUT = 900.0
WHOLE_RUN_WATCHDOG = 7200.0


def now_iso():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="microseconds")


def sha256(path: Path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest().upper()


def json_default(obj):
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")


def atomic_json(path: Path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True, allow_nan=False, default=json_default)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_npz(path: Path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_joblib(path: Path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    joblib.dump(obj, tmp)
    os.replace(tmp, path)


def write_csv(path: Path, rows):
    if not rows:
        raise RuntimeError(f"empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class Runtime:
    def __init__(self, phase, planned):
        self.phase = phase
        self.planned = planned
        self.attempt = str(uuid.uuid4())
        self.phase_t0 = time.monotonic()
        self.unit_t0 = self.phase_t0
        self.completed = 0
        self.unit = "preflight"
        self.log_path = RUN / "logs" / "run.log"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, message):
        line = f"{now_iso()} phase={self.phase} attempt={self.attempt} {message}"
        print(line, flush=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())

    def start_unit(self, unit):
        self.unit = unit
        self.unit_t0 = time.monotonic()
        self.heartbeat(0, None, "unit_start")

    def heartbeat(self, inner_completed=None, inner_total=None, event="heartbeat"):
        elapsed = time.monotonic() - self.phase_t0
        unit_elapsed = time.monotonic() - self.unit_t0
        if elapsed > WHOLE_RUN_WATCHDOG:
            raise TimeoutError("whole-run watchdog exceeded")
        if unit_elapsed > PER_UNIT_TIMEOUT:
            raise TimeoutError(f"per-unit timeout exceeded: {self.unit}")
        last_cp = latest_checkpoint_time()
        hb = {
            "timestamp": now_iso(), "event": event, "run_id": RUN_ID,
            "unit_id": self.unit, "attempt_id": self.attempt, "pid": os.getpid(),
            "phase": self.phase, "phase_started_at": None,
            "unit_elapsed_seconds": unit_elapsed,
            "completed_atomic_units": self.completed,
            "planned_atomic_units": self.planned,
            "last_durable_checkpoint_at": last_cp,
            "process_cpu_seconds": time.process_time(),
            "wrapper_cpu_seconds": None,
            "process_tree_cpu_seconds": time.process_time(),
            "sampled_pids": [os.getpid()],
            "inner_completed": inner_completed, "inner_total": inner_total,
        }
        atomic_json(RUN / "runtime" / "heartbeat.json", hb)
        progress = RUN / "runtime" / "progress.jsonl"
        progress.parent.mkdir(parents=True, exist_ok=True)
        with progress.open("a", encoding="utf-8") as f:
            f.write(json.dumps(hb, sort_keys=True, allow_nan=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def finish_unit(self, checkpoint):
        self.completed += 1
        self.heartbeat(None, None, "unit_complete")
        self.log(f"unit_complete unit={self.unit} checkpoint={checkpoint}")


def latest_checkpoint_time():
    paths = [p for p in (RUN / "checkpoints").glob("**/*") if p.is_file()]
    if not paths:
        return None
    return datetime.fromtimestamp(max(p.stat().st_mtime for p in paths), timezone.utc).astimezone().isoformat(timespec="seconds")


def base_params(df):
    air = df["Air temperature [K]"].to_numpy(float)
    proc = df["Process temperature [K]"].to_numpy(float)
    x = air - air.mean()
    rho = float(np.corrcoef(x[:-1], x[1:])[0, 1])
    return {
        "air_mu": float(air.mean()), "air_rho": rho,
        "air_sig": float(np.std(x) * np.sqrt(1 - rho ** 2)),
        "air_sd_stat": float(np.std(air)),
        "type_probs": [float((df["Type"] == t).mean()) for t in ["L", "M", "H"]],
        "twf_lo": TWF_LO, "twf_hi": TWF_HI,
        "inc_by_type": INC_BY_TYPE.tolist(),
    }


def load_pools(df):
    air = df["Air temperature [K]"].to_numpy(float)
    proc = df["Process temperature [K]"].to_numpy(float)
    return {"dT": proc - air, "tq": df["Torque [Nm]"].to_numpy(float), "rpm": df["Rotational speed [rpm]"].to_numpy(float)}


def gen_episode(rng, p, pools, shocks=True):
    ty = int(rng.choice(3, p=p["type_probs"]))
    inc = float(INC_BY_TYPE[ty])
    w_twf = float(rng.uniform(TWF_LO, TWF_HI))
    air = p["air_mu"] + rng.normal(0, p["air_sd_stat"])
    wear = 0.0
    rows = []
    fail_mode = None
    n = len(pools["tq"])
    c = 2 * np.pi / 60.0
    for _ in range(MAX_CYCLES_WATCHDOG):
        air = p["air_mu"] + p["air_rho"] * (air - p["air_mu"]) + rng.normal(0, p["air_sig"])
        j = int(rng.integers(n))
        d_t, tq, rpm = float(pools["dT"][j]), float(pools["tq"][j]), float(pools["rpm"][j])
        proc = air + d_t
        wear += inc
        rows.append((ty, air, proc, rpm, tq, wear))
        power = tq * rpm * c
        if wear >= w_twf:
            fail_mode = "TWF"
        elif wear * tq > OSF_THR[ty]:
            fail_mode = "OSF"
        elif shocks and d_t < 8.6 and rpm < 1380:
            fail_mode = "HDF"
        elif shocks and (power < 3500 or power > 9000):
            fail_mode = "PWF"
        elif shocks and rng.random() < 0.001:
            fail_mode = "RNF"
        if fail_mode:
            break
    x = np.asarray(rows, dtype=float)
    t = len(x)
    return {"X": x, "rul": np.arange(t - 1, -1, -1, dtype=float),
            "fail_mode": fail_mode or "CENSOR", "T": t, "w_twf": w_twf}


def gen_pool(seed, n_ep, p, pools, shocks, runtime=None):
    rng = np.random.default_rng(seed)
    eps = []
    stride = max(1, n_ep // 6)
    for i in range(n_ep):
        eps.append(gen_episode(rng, p, pools, shocks=shocks))
        if runtime is not None and ((i + 1) % stride == 0 or i + 1 == n_ep):
            runtime.heartbeat(i + 1, n_ep, "inner_progress")
    return eps


def save_pool(path, eps):
    x = np.vstack([e["X"] for e in eps])
    rul = np.concatenate([e["rul"] for e in eps])
    eid = np.concatenate([np.full(e["T"], i, dtype=int) for i, e in enumerate(eps)])
    atomic_npz(path, X=x, rul=rul, eid=eid,
               modes=np.asarray([e["fail_mode"] for e in eps]),
               wtwf=np.asarray([e["w_twf"] for e in eps]),
               Ts=np.asarray([e["T"] for e in eps]))


def valid_pool(path, expected_episodes):
    try:
        z = np.load(path, allow_pickle=True)
        return (set(["X", "rul", "eid", "modes", "wtwf", "Ts"]).issubset(z.files)
                and z["X"].ndim == 2 and z["X"].shape[1] == 6
                and len(z["modes"]) == expected_episodes
                and len(z["wtwf"]) == expected_episodes
                and len(z["Ts"]) == expected_episodes
                and len(z["X"]) == len(z["rul"]) == len(z["eid"])
                and np.isfinite(z["X"]).all() and np.isfinite(z["rul"]).all())
    except Exception:
        return False


def structural_counts(z):
    x, eid = z["X"].astype(float), z["eid"].astype(int)
    bounds = np.searchsorted(eid, np.arange(len(z["modes"]) + 1))
    violations = {"type_increment": 0, "twf_support": 0, "preterminal_rule": 0,
                  "terminal_rule": 0, "watchdog_censor": 0}
    c = 2 * np.pi / 60.0
    for e, mode in enumerate(z["modes"].astype(str)):
        a, b = int(bounds[e]), int(bounds[e + 1])
        xx = x[a:b]
        ty = int(xx[0, 0])
        if np.any(xx[:, 0] != ty):
            violations["type_increment"] += 1
        increments = np.diff(np.r_[0.0, xx[:, 5]])
        violations["type_increment"] += int(np.sum(~np.isclose(increments, INC_BY_TYPE[ty])))
        wt = float(z["wtwf"][e])
        if not (TWF_LO <= wt < TWF_HI):
            violations["twf_support"] += 1
        def deterministic(row):
            wear, tq, rpm = row[5], row[4], row[3]
            d_t = row[2] - row[1]
            return (wear >= wt, wear * tq > OSF_THR[ty], d_t < 8.6 and rpm < 1380,
                    tq * rpm * c < 3500 or tq * rpm * c > 9000)
        for row in xx[:-1]:
            if any(deterministic(row)):
                violations["preterminal_rule"] += 1
        d = deterministic(xx[-1])
        expected = "TWF" if d[0] else "OSF" if d[1] else "HDF" if d[2] else "PWF" if d[3] else "RNF"
        if mode == "CENSOR":
            violations["watchdog_censor"] += 1
        elif mode != expected:
            violations["terminal_rule"] += 1
    return violations


def configs():
    out = [{"id": "abs_top2_q2", "family": "abs_existing", "kind": "abs", "topk": 2, "quorum": 2}]
    for topk in [1, 2]:
        for quorum in [1, 2, 3]:
            out.append({"id": f"signed_top{topk}_q{quorum}", "family": "signed_top", "kind": "signed_top", "topk": topk, "quorum": quorum})
    for threshold in [0.25, 0.50, 0.75]:
        for quorum in [1, 2, 3]:
            out.append({"id": f"signed_share{threshold:g}_q{quorum}", "family": "signed_share", "kind": "signed_share", "threshold": threshold, "quorum": quorum})
    for threshold in [0.0, 0.01, 0.025, 0.05, 0.10]:
        for quorum in [1, 2, 3]:
            out.append({"id": f"cf_reset{threshold:g}_q{quorum}", "family": "counterfactual_reset", "kind": "counterfactual", "threshold": threshold, "quorum": quorum})
    return out


CONFIGS = configs()
FAMILIES = ["abs_existing", "signed_top", "signed_share", "counterfactual_reset"]


def shap_positive(explainer, x):
    values = explainer.shap_values(x)
    if isinstance(values, list):
        values = values[1]
    elif values.ndim == 3:
        values = values[..., 1]
    return values


def compute_masks(z, model, gate_models, runtime):
    x = z["X"].astype(float)
    rul = np.maximum(model.predict(x), 0.0)
    cand = np.where(rul <= max(H_SELECT))[0]
    per_model = []
    for gi, gate_model in enumerate(gate_models):
        phi = shap_positive(shap.TreeExplainer(gate_model), x[cand])
        abs_top2 = np.any(np.argsort(-np.abs(phi), axis=1)[:, :2] == 5, axis=1)
        positive = phi[:, 5] > 0
        signed_top = {k: positive & np.any(np.argsort(-phi, axis=1)[:, :k] == 5, axis=1) for k in [1, 2]}
        pos_sum = np.maximum(phi, 0.0).sum(axis=1)
        share = np.divide(np.maximum(phi[:, 5], 0.0), pos_sum, out=np.zeros(len(cand)), where=pos_sum > 0)
        x0 = x[cand].copy()
        x0[:, 5] = 0.0
        delta = gate_model.predict_proba(x[cand])[:, 1] - gate_model.predict_proba(x0)[:, 1]
        per_model.append({"abs_top2": abs_top2, "signed_top": signed_top, "share": share, "delta": delta})
        runtime.heartbeat(gi + 1, len(gate_models), "gate_model_complete")
    masks = []
    for cfg in CONFIGS:
        votes = []
        for item in per_model:
            if cfg["kind"] == "abs":
                vote = item["abs_top2"]
            elif cfg["kind"] == "signed_top":
                vote = item["signed_top"][cfg["topk"]]
            elif cfg["kind"] == "signed_share":
                vote = item["share"] >= cfg["threshold"]
            else:
                vote = item["delta"] > cfg["threshold"]
            votes.append(vote)
        masks.append(np.sum(np.vstack(votes), axis=0) >= cfg["quorum"])
    return rul, cand, np.vstack(masks)


def build_episodes(z, rul):
    eid = z["eid"].astype(int)
    bounds = np.searchsorted(eid, np.arange(len(z["modes"]) + 1))
    eps = []
    for e in range(len(z["modes"])):
        a, b = int(bounds[e]), int(bounds[e + 1])
        ty = int(z["X"][a, 0])
        eps.append({"a": a, "b": b, "T": b - a, "rul": rul[a:b],
                    "wear": z["X"][a:b, 5].astype(float),
                    "wtwf": float(z["wtwf"][e]), "inc": float(INC_BY_TYPE[ty])})
    return eps


def summarize(outcomes, ratio):
    op = float(sum(o["op"] for o in outcomes))
    down = float(sum(o["down"] for o in outcomes))
    n_prev = int(sum(o["prev"] for o in outcomes))
    n_fail = int(sum(o["fail"] for o in outcomes))
    rems = np.asarray([o["rem"] for o in outcomes if o["rem"] is not None], dtype=float)
    cost = n_prev * CP + n_fail * ratio * CP + CD_RATE * down
    return {"cost_rate": float(cost / op),
            "excess15_per_op": float(np.sum(np.maximum(rems - 15.0, 0.0)) / op),
            "availability": float(op / (op + down)), "n_prev": n_prev,
            "n_fail": n_fail, "mean_rem": float(np.mean(rems)) if len(rems) else 0.0}


def evaluate(eps, h, ratio, gate_full=None):
    outcomes = []
    for ep in eps:
        mask = ep["rul"] <= h
        if gate_full is not None:
            mask = mask & gate_full[ep["a"]:ep["b"]]
        idx = np.flatnonzero(mask[:ep["T"] - 1])
        if len(idx):
            t = int(idx[0])
            rem = float((ep["wtwf"] - ep["wear"][t]) / ep["inc"])
            outcomes.append({"prev": 1, "fail": 0, "op": t + 1, "down": DP, "rem": rem})
        else:
            outcomes.append({"prev": 0, "fail": 1, "op": ep["T"], "down": DC, "rem": None})
    return summarize(outcomes, ratio)


def full_mask(n, cand, row):
    out = np.zeros(n, dtype=bool)
    out[cand] = row
    return out


def holm(pvalues):
    order = np.argsort(pvalues)
    out = np.empty(len(pvalues), dtype=float)
    running = 0.0
    m = len(pvalues)
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[int(idx)]))
        out[int(idx)] = running
    return out.tolist()


def source_inputs():
    paths = [SCRIPT, DESIGN, CODE / "common.py", CODE / "simulator.py", CODE / "stage2_calib.py",
             DATA / "ai4i2020.csv", PREV_SELECTION, PREV_FAMILIES]
    paths += [DATA / f"gaterf_{g}.joblib" for g in range(3)]
    return paths


def input_manifest():
    paths = source_inputs()
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError("; ".join(missing))
    return [{"path": str(p.relative_to(ROOT)).replace("\\", "/"), "bytes": p.stat().st_size, "sha256": sha256(p)} for p in paths]


def immutable_outputs():
    excluded = {"run_manifest.json", "run_status.json", "calibration_manifest.json", "heartbeat.json", "progress.jsonl", "run.log"}
    roots = [RUN / "smoke", RUN / "raw", RUN / "checkpoints", RUN / "processed", RUN / "metrics", RUN / "decision"]
    return sorted(p for root in roots if root.exists() for p in root.rglob("*") if p.is_file() and p.name not in excluded)


def make_manifest(command, started, elapsed, path):
    obj = {"schema_version": 1, "run_id": RUN_ID, "started_at": started,
           "ended_at": now_iso(), "elapsed_seconds": elapsed, "command": command,
           "inputs": input_manifest(),
           "outputs": [{"path": str(p.relative_to(ROOT)).replace("\\", "/"),
                         "bytes": p.stat().st_size, "sha256": sha256(p)} for p in immutable_outputs()],
           "environment": {"python": sys.version, "platform": platform.platform(),
                           "numpy": np.__version__, "scipy": scipy.__version__,
                           "shap": shap.__version__, "scikit_learn": sklearn.__version__}}
    atomic_json(path, obj)
    return obj


def phase_smoke(args):
    result = RUN / "smoke" / "SMOKE_RESULT.json"
    if result.is_file():
        print("smoke already complete")
        return 0
    rt = Runtime("smoke", 2)
    marker = RUN / "smoke" / "INJECTION_MARKER.json"
    df = load_ai4i()
    p, pools = base_params(df), load_pools(df)
    for idx, seed in enumerate([250825501, 250825502], start=1):
        out = RUN / "smoke" / f"unit_{idx}.npz"
        if valid_pool(out, 60):
            rt.completed += 1
            continue
        rt.start_unit(f"smoke_{idx}")
        eps = gen_pool(seed, 60, p, pools, True, rt)
        save_pool(out, eps)
        cp = RUN / "checkpoints" / "smoke" / f"unit_{idx}.json"
        atomic_json(cp, {"seed": seed, "episodes": 60, "sha256": sha256(out), "attempt_id": rt.attempt})
        rt.finish_unit(cp)
        if args.inject_after == idx and not marker.exists():
            atomic_json(marker, {"injected_after": idx, "attempt_id": rt.attempt,
                                 "pid": os.getpid(), "preserved_path": str(out),
                                 "preserved_sha256": sha256(out), "at": now_iso()})
            atomic_json(RUN / "run_status.json", {"status": "INTERRUPTED_EXPECTED", "phase": "smoke", "exit_code": 75, "attempt_id": rt.attempt})
            rt.log("controlled_interruption exit=75")
            return 75
    if not marker.is_file():
        raise RuntimeError("smoke requires an injected first attempt")
    m = json.load(marker.open(encoding="utf-8"))
    preserved = Path(m["preserved_path"])
    checks = {"attempt_changed": rt.attempt != m["attempt_id"],
              "pid_or_attempt_changed": os.getpid() != m["pid"] or rt.attempt != m["attempt_id"],
              "checkpoint_hash_preserved": preserved.is_file() and sha256(preserved) == m["preserved_sha256"],
              "all_units_valid": all(valid_pool(RUN / "smoke" / f"unit_{i}.npz", 60) for i in [1, 2])}
    progress = [json.loads(line) for line in (RUN / "runtime" / "progress.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    checks["advancing_heartbeats"] = len(progress) >= 4 and len({r["attempt_id"] for r in progress if r["phase"] == "smoke"}) >= 2
    payload = {"schema_version": 1, "run_id": RUN_ID, "verdict": "PASS" if all(checks.values()) else "FAIL",
               "checks": checks, "first_attempt": m["attempt_id"], "resume_attempt": rt.attempt,
               "preserved_sha256": m["preserved_sha256"], "completed_at": now_iso()}
    atomic_json(result, payload)
    atomic_json(RUN / "run_status.json", {"status": "SMOKE_PASSED", "phase": "smoke", "exit_code": 0})
    if payload["verdict"] != "PASS":
        raise RuntimeError("durability smoke failed")
    return 0


def phase_calibration():
    decision_path = RUN / "decision" / "calibration_decision.json"
    if decision_path.is_file():
        print("calibration decision already immutable")
        return 0 if json.load(decision_path.open(encoding="utf-8"))["decision"] == "PASS" else 2
    smoke = RUN / "smoke" / "SMOKE_RESULT.json"
    if not smoke.is_file() or json.load(smoke.open(encoding="utf-8"))["verdict"] != "PASS":
        raise RuntimeError("durability smoke PASS required")
    rt = Runtime("calibration", 11)
    started, t0 = now_iso(), time.monotonic()
    df = load_ai4i()
    p, pools = base_params(df), load_pools(df)
    atomic_json(RUN / "metrics" / "repaired_parameters.json", p)
    for seed in CAL_SEEDS:
        out = RUN / "raw" / "calibration" / f"pool_seed_{seed}.npz"
        cp = RUN / "checkpoints" / "calibration" / f"seed_{seed}.json"
        if valid_pool(out, 600) and cp.is_file() and json.load(cp.open(encoding="utf-8")).get("sha256") == sha256(out):
            rt.completed += 1
            continue
        rt.start_unit(f"calibration_seed_{seed}")
        eps = gen_pool(seed, 600, p, pools, True, rt)
        save_pool(out, eps)
        atomic_json(cp, {"seed": seed, "episodes": 600, "rows": int(sum(e["T"] for e in eps)), "sha256": sha256(out)})
        rt.finish_unit(cp)

    rt.start_unit("calibration_reducer")
    zs = [np.load(RUN / "raw" / "calibration" / f"pool_seed_{s}.npz", allow_pickle=True) for s in CAL_SEEDS]
    x = np.vstack([z["X"] for z in zs])
    modes = np.concatenate([z["modes"].astype(str) for z in zs])
    violations = {k: 0 for k in ["type_increment", "twf_support", "preterminal_rule", "terminal_rule", "watchdog_censor"]}
    for z in zs:
        for k, v in structural_counts(z).items():
            violations[k] += int(v)
    real = {"air": df["Air temperature [K]"].to_numpy(float),
            "proc": df["Process temperature [K]"].to_numpy(float),
            "rpm": df["Rotational speed [rpm]"].to_numpy(float),
            "torque": df["Torque [Nm]"].to_numpy(float),
            "wear": df["Tool wear [min]"].to_numpy(float)}
    sim = {"air": x[:, 1], "proc": x[:, 2], "rpm": x[:, 3], "torque": x[:, 4], "wear": x[:, 5]}
    ks = {k: float(stats.ks_2samp(real[k], sim[k]).statistic) for k in sim}
    mode_names = ["TWF", "HDF", "PWF", "OSF", "RNF"]
    counts = {m: int(np.sum(modes == m)) for m in mode_names}
    cycles = len(x)
    sim_rates = {m: 1000.0 * counts[m] / cycles for m in mode_names}
    real_rates = {m: 1000.0 * float(df[m].sum()) / len(df) for m in mode_names}
    rate_ratios = {m: sim_rates[m] / real_rates[m] for m in mode_names}
    episode_types = np.concatenate([z["X"][np.r_[0, np.cumsum(z["Ts"][:-1])].astype(int), 0].astype(int) for z in zs])
    type_props = {name: float(np.mean(episode_types == i)) for i, name in enumerate(["L", "M", "H"])}
    real_type_props = {name: float(np.mean(df["Type"].to_numpy() == name)) for name in ["L", "M", "H"]}
    checks = {
        "schema_finite_6000": len(modes) == 6000 and np.isfinite(x).all(),
        "zero_structural_violations": sum(violations.values()) == 0,
        "zero_censor": counts.get("CENSOR", 0) == 0 and violations["watchdog_censor"] == 0,
        "mode_minimums": all(counts[m] >= 100 for m in ["TWF", "HDF", "PWF", "OSF"]) and counts["RNF"] >= 10,
        "type_proportions": all(abs(type_props[t] - real_type_props[t]) <= 0.02 for t in ["L", "M", "H"]),
        "unaffected_channel_ks": ks["air"] <= 0.089 and ks["proc"] <= 0.133 and ks["rpm"] <= 0.024 and ks["torque"] <= 0.024,
        "failure_rate_sanity": all(0.20 <= rate_ratios[m] <= 5.00 for m in mode_names),
    }
    summary = {"schema_version": 1, "run_id": RUN_ID, "seeds": CAL_SEEDS,
               "episodes": int(len(modes)), "cycles": int(cycles), "violations": violations,
               "mode_counts": counts, "rates_per_1000_cycles": sim_rates,
               "reference_rates_per_1000_rows": real_rates, "rate_ratios": rate_ratios,
               "type_proportions": type_props, "reference_type_proportions": real_type_props,
               "ks": ks, "means": {k: {"sim": float(np.mean(sim[k])), "real": float(np.mean(real[k]))} for k in sim},
               "checks": checks}
    atomic_json(RUN / "metrics" / "calibration_summary.json", summary)
    decision = "PASS" if all(checks.values()) else "K1_CALIBRATION_FAIL_STOP_D0"
    atomic_json(decision_path, {"schema_version": 1, "run_id": RUN_ID, "decision": decision,
                                "all_checks_pass": all(checks.values()), "checks": checks,
                                "no_retry_rule": True, "decided_at": now_iso()})
    atomic_json(RUN / "checkpoints" / "calibration" / "reducer.json", {"decision": decision, "summary_sha256": sha256(RUN / "metrics" / "calibration_summary.json")})
    rt.finish_unit(RUN / "checkpoints" / "calibration" / "reducer.json")
    manifest = make_manifest("run_e5.py --phase calibration", started, time.monotonic() - t0, RUN / "calibration_manifest.json")
    atomic_json(RUN / "run_status.json", {"status": "CALIBRATION_PASSED_BATTERY_AUTHORIZED" if decision == "PASS" else "CALIBRATION_FAILED_TERMINAL",
                                           "phase": "calibration", "exit_code": 0 if decision == "PASS" else 2,
                                           "elapsed_seconds": manifest["elapsed_seconds"]})
    return 0 if decision == "PASS" else 2


def load_mask_pool(pool_path, mask_path):
    z = np.load(pool_path, allow_pickle=True)
    m = np.load(mask_path, allow_pickle=True)
    return z, m["rul"].astype(float), m["cand"].astype(int), m["masks"].astype(bool)


def phase_battery():
    final_decision = RUN / "decision" / "e5_decision.json"
    if final_decision.is_file():
        print("battery decision already immutable")
        return 0
    calibration = RUN / "decision" / "calibration_decision.json"
    if not calibration.is_file() or json.load(calibration.open(encoding="utf-8"))["decision"] != "PASS":
        raise RuntimeError("calibration PASS required")
    if shutil.disk_usage(RUN).free < 3 * 1024 ** 3:
        raise RuntimeError("disk preflight failed: <3 GB free")
    rt = Runtime("battery", 26)
    started, t0 = now_iso(), time.monotonic()
    df = load_ai4i()
    p, pools = base_params(df), load_pools(df)
    gate_models = [joblib.load(DATA / f"gaterf_{g}.joblib") for g in range(3)]

    for index, seed in enumerate(TRAIN_SEEDS):
        model_path = RUN / "raw" / "rul" / f"model_{index}.joblib"
        metric_path = RUN / "raw" / "rul" / f"metrics_{index}.json"
        cp = RUN / "checkpoints" / "battery" / f"model_{index}.json"
        if model_path.is_file() and metric_path.is_file() and cp.is_file() and json.load(cp.open(encoding="utf-8")).get("model_sha256") == sha256(model_path):
            rt.completed += 1
            continue
        rt.start_unit(f"rul_model_{index}")
        tr = gen_pool(seed, 400, p, pools, False, rt)
        te = gen_pool(seed + 1000, 200, p, pools, False, rt)
        xtr = np.vstack([e["X"] for e in tr]); ytr = np.concatenate([e["rul"] for e in tr])
        xte = np.vstack([e["X"] for e in te]); yte = np.concatenate([e["rul"] for e in te])
        model = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.08, random_state=index)
        model.fit(xtr, ytr)
        pred = np.maximum(model.predict(xte), 0.0)
        atomic_joblib(model_path, model)
        atomic_json(metric_path, {"seed": seed, "train_episodes": 400, "test_episodes": 200,
                                  "rmse": float(np.sqrt(np.mean((pred - yte) ** 2))),
                                  "mae": float(np.mean(np.abs(pred - yte)))})
        atomic_json(cp, {"seed": seed, "model_sha256": sha256(model_path), "metrics_sha256": sha256(metric_path)})
        rt.finish_unit(cp)

    all_pool_specs = [("validation", seed, 300, i) for i, seed in enumerate(VAL_SEEDS)]
    all_pool_specs += [("evaluation", seed, 400, i % 5) for i, seed in enumerate(EVAL_SEEDS)]
    for kind, seed, n_ep, model_index in all_pool_specs:
        pool_path = RUN / "raw" / "pools" / f"{kind}_{seed}.npz"
        mask_path = RUN / "raw" / "masks" / f"{kind}_{seed}.npz"
        cp = RUN / "checkpoints" / "battery" / f"{kind}_{seed}.json"
        if valid_pool(pool_path, n_ep) and mask_path.is_file() and cp.is_file():
            rec = json.load(cp.open(encoding="utf-8"))
            if rec.get("pool_sha256") == sha256(pool_path) and rec.get("mask_sha256") == sha256(mask_path):
                rt.completed += 1
                continue
        rt.start_unit(f"{kind}_{seed}")
        eps = gen_pool(seed, n_ep, p, pools, True, rt)
        save_pool(pool_path, eps)
        z = np.load(pool_path, allow_pickle=True)
        model = joblib.load(RUN / "raw" / "rul" / f"model_{model_index}.joblib")
        rul, cand, masks = compute_masks(z, model, gate_models, rt)
        atomic_npz(mask_path, rul=rul, cand=cand, masks=masks,
                   config_ids=np.asarray([c["id"] for c in CONFIGS]))
        atomic_json(cp, {"seed": seed, "episodes": n_ep, "model_index": model_index,
                         "pool_sha256": sha256(pool_path), "mask_sha256": sha256(mask_path),
                         "rows": int(len(z["X"])), "candidates": int(len(cand))})
        rt.finish_unit(cp)

    rt.start_unit("battery_reducer")
    pool_data = {"validation": {}, "evaluation": {}}
    for kind, seed, _, _ in all_pool_specs:
        z, rul, cand, masks = load_mask_pool(RUN / "raw" / "pools" / f"{kind}_{seed}.npz", RUN / "raw" / "masks" / f"{kind}_{seed}.npz")
        pool_data[kind][seed] = {"z": z, "rul": rul, "cand": cand, "masks": masks, "eps": build_episodes(z, rul)}
    cfg_index = {c["id"]: i for i, c in enumerate(CONFIGS)}
    selection_rows = []
    ungated_selected = {}
    for val_seed, pool in pool_data["validation"].items():
        n = len(pool["z"]["X"])
        for ratio in RATIOS:
            scalar = [(evaluate(pool["eps"], h, ratio), h) for h in H_SELECT]
            best_scalar = min(scalar, key=lambda x: (x[0]["cost_rate"], x[1]))
            ungated_selected[(val_seed, ratio)] = int(best_scalar[1])
            for family in FAMILIES:
                candidates = []
                for cfg in [c for c in CONFIGS if c["family"] == family]:
                    gate = full_mask(n, pool["cand"], pool["masks"][cfg_index[cfg["id"]]])
                    for h in H_SELECT:
                        met = evaluate(pool["eps"], h, ratio, gate)
                        candidates.append((met["cost_rate"], met["excess15_per_op"], h, cfg["id"], met))
                best = min(candidates, key=lambda x: (x[0], x[1], x[2], x[3]))
                selection_rows.append({"validation_seed": val_seed, "ratio": ratio, "family": family,
                                       "config_id": best[3], "h": best[2], "ungated_h": best_scalar[1],
                                       **{f"validation_{k}": v for k, v in best[4].items()}})

    eval_rows = []
    for eval_seed, pool in pool_data["evaluation"].items():
        n = len(pool["z"]["X"])
        scalar_cache = {(ratio, h): evaluate(pool["eps"], h, ratio) for ratio in RATIOS for h in H_MATCH}
        for selected in selection_rows:
            ratio, val_seed = int(selected["ratio"]), int(selected["validation_seed"])
            cfg_id, h = selected["config_id"], int(selected["h"])
            gate = full_mask(n, pool["cand"], pool["masks"][cfg_index[cfg_id]])
            gated = evaluate(pool["eps"], h, ratio, gate)
            ungated = evaluate(pool["eps"], ungated_selected[(val_seed, ratio)], ratio)
            matched_h = min(H_MATCH, key=lambda q: (abs(scalar_cache[(ratio, q)]["n_prev"] - gated["n_prev"]), scalar_cache[(ratio, q)]["cost_rate"], q))
            matched = scalar_cache[(ratio, matched_h)]
            eval_rows.append({"validation_seed": val_seed, "evaluation_seed": eval_seed,
                              "ratio": ratio, "family": selected["family"], "config_id": cfg_id,
                              "h": h, "ungated_h": ungated_selected[(val_seed, ratio)], "matched_h": matched_h,
                              **{f"gate_{k}": v for k, v in gated.items()},
                              **{f"ungated_{k}": v for k, v in ungated.items()},
                              **{f"matched_{k}": v for k, v in matched.items()}})

    tests = []
    for family in FAMILIES:
        for ratio in HEADLINE:
            rows = [r for r in eval_rows if r["family"] == family and r["ratio"] == ratio]
            for comparator in ["ungated", "matched"]:
                for metric in ["cost_rate", "excess15_per_op"]:
                    diffs = []
                    for eval_seed in EVAL_SEEDS:
                        er = [r for r in rows if r["evaluation_seed"] == eval_seed]
                        diffs.append(float(np.mean([r[f"gate_{metric}"] - r[f"{comparator}_{metric}"] for r in er])))
                    diffs = np.asarray(diffs)
                    if np.allclose(diffs, 0):
                        stat_value, pvalue = 0.0, 1.0
                    else:
                        w = wilcoxon(diffs, alternative="two-sided", method="auto")
                        stat_value, pvalue = float(w.statistic), float(w.pvalue)
                    tests.append({"family": family, "ratio": ratio, "comparator": comparator,
                                  "metric": metric, "mean_diff_gate_minus_comparator": float(np.mean(diffs)),
                                  "wilcoxon_stat": stat_value, "p_unadjusted": pvalue})
    for row, p_adj in zip(tests, holm([r["p_unadjusted"] for r in tests])):
        row["p_holm_48"] = p_adj

    summary = {"by_ratio": {}, "decision": {}}
    family_passes = {family: [] for family in FAMILIES}
    for ratio in RATIOS:
        summary["by_ratio"][str(ratio)] = {}
        for family in FAMILIES:
            rows = [r for r in eval_rows if r["family"] == family and r["ratio"] == ratio]
            means = {side: {metric: float(np.mean([r[f"{side}_{metric}"] for r in rows]))
                            for metric in ["cost_rate", "excess15_per_op", "n_prev", "n_fail", "availability", "mean_rem"]}
                     for side in ["gate", "ungated", "matched"]}
            ratio_tests = [t for t in tests if t["family"] == family and t["ratio"] == ratio]
            cost_sig = ratio in HEADLINE and all(next(t for t in ratio_tests if t["comparator"] == comp and t["metric"] == "cost_rate")["p_holm_48"] < 0.05 for comp in ["ungated", "matched"])
            passed = bool(ratio in HEADLINE and means["gate"]["cost_rate"] < means["ungated"]["cost_rate"]
                          and means["gate"]["cost_rate"] < means["matched"]["cost_rate"]
                          and means["gate"]["excess15_per_op"] <= means["ungated"]["excess15_per_op"]
                          and means["gate"]["excess15_per_op"] <= means["matched"]["excess15_per_op"] and cost_sig)
            if ratio in HEADLINE:
                family_passes[family].append(passed)
            summary["by_ratio"][str(ratio)][family] = {"means": means, "headline_ratio_success": passed,
                "selected_configs": [r["config_id"] for r in selection_rows if r["family"] == family and r["ratio"] == ratio],
                "selected_h": [int(r["h"]) for r in selection_rows if r["family"] == family and r["ratio"] == ratio],
                "selected_ungated_h": [int(r["ungated_h"]) for r in selection_rows if r["family"] == family and r["ratio"] == ratio]}
    successful = [family for family, flags in family_passes.items() if sum(flags) >= 2]
    branch = "K3_ENVIRONMENT_SPECIFIC_GATE_FAMILY_PASSED" if successful else "K2_NEGATIVE_PROTOCOL_TRANSPORTABILITY_SUPPORTED_N2"
    summary["decision"] = {"branch": branch, "family_headline_pass_counts": {k: int(sum(v)) for k, v in family_passes.items()},
                           "successful_families": successful, "positive_program_remains_killed": True,
                           "plant_generalization": False, "one_shot_no_rerun": True}
    if len(CONFIGS) != 31 or len(selection_rows) != 80 or len(eval_rows) != 1200 or len(tests) != 48:
        raise RuntimeError("cardinality mismatch")
    for rows in [selection_rows, eval_rows, tests]:
        for row in rows:
            for value in row.values():
                if isinstance(value, float) and not math.isfinite(value):
                    raise RuntimeError("non-finite output")
    write_csv(RUN / "processed" / "family_selection_rows.csv", selection_rows)
    write_csv(RUN / "processed" / "family_evaluation_rows.csv", eval_rows)
    write_csv(RUN / "processed" / "family_tests.csv", tests)
    atomic_json(RUN / "metrics" / "e5_summary.json", {"schema_version": 1, "run_id": RUN_ID,
                                                       "configs": CONFIGS, "summary": summary, "tests": tests})
    atomic_json(final_decision, {"schema_version": 1, "run_id": RUN_ID, **summary["decision"], "decided_at": now_iso()})
    atomic_json(RUN / "checkpoints" / "battery" / "reducer.json", {"branch": branch, "summary_sha256": sha256(RUN / "metrics" / "e5_summary.json")})
    rt.finish_unit(RUN / "checkpoints" / "battery" / "reducer.json")
    manifest = make_manifest("run_e5.py --phase battery", started, time.monotonic() - t0, RUN / "run_manifest.json")
    atomic_json(RUN / "run_status.json", {"status": "COMPLETED", "phase": "battery", "exit_code": 0,
                                           "elapsed_seconds": manifest["elapsed_seconds"], "decision": branch})
    return 0


def phase_verify():
    manifest_path = RUN / "run_manifest.json"
    if not manifest_path.is_file():
        manifest_path = RUN / "calibration_manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError("no manifest to verify")
    manifest = json.load(manifest_path.open(encoding="utf-8"))
    mismatches = []
    for item in manifest["inputs"] + manifest["outputs"]:
        path = ROOT / item["path"]
        if not path.is_file() or path.stat().st_size != item["bytes"] or sha256(path) != item["sha256"]:
            mismatches.append(item["path"])
    payload = {"verified_at": now_iso(), "manifest": str(manifest_path.relative_to(ROOT)).replace("\\", "/"),
               "inputs": len(manifest["inputs"]), "outputs": len(manifest["outputs"]),
               "hash_mismatches": mismatches, "verdict": "PASS" if not mismatches else "FAIL"}
    print(json.dumps(payload, indent=2))
    return 0 if not mismatches else 3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["smoke", "calibration", "battery", "verify"], required=True)
    parser.add_argument("--inject-after", type=int, default=0)
    args = parser.parse_args()
    atomic_json(RUN / "run_status.json", {"status": "RUNNING", "phase": args.phase, "attempt_started_at": now_iso(), "pid": os.getpid()})
    try:
        if args.phase == "smoke":
            return phase_smoke(args)
        if args.phase == "calibration":
            return phase_calibration()
        if args.phase == "battery":
            return phase_battery()
        return phase_verify()
    except Exception as exc:
        atomic_json(RUN / "run_status.json", {"status": "FAILED", "phase": args.phase, "exit_code": 1,
                                               "ended_at": now_iso(), "error": repr(exc)})
        raise


if __name__ == "__main__":
    raise SystemExit(main())
