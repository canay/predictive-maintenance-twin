"""Recompute stored results and compare them with the files of this repository.

    python run_checks.py quick        which accounting rule is right, and tests of both rules (about 1 minute, NumPy only)
    python run_checks.py              the same, and the main results from the stored simulations (about 5 minutes, needs requirements.txt)
    python run_checks.py all          also the rebuilt selections of all 300 replicates and the comparison under the mode-aware plan (about 30 minutes)

The AI4I table is fetched from OpenML when it is needed and missing. Every program writes its result file again; numbers are compared with the stored
file to a relative difference of 1e-6, and the stored file is put back.
"""
import csv
import io
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

R = Path(__file__).resolve().parent
MAIN, MODE = "experiments/tool_renewal_plan", "experiments/tool_mode_aware_plan"
QUICK = [("which rule agrees with machines that run on", "evaluator", ["validate_rule.py"], []), ("tests of both accounting rules", "evaluator", ["test_accounting.py"], [])]
MIDDLE = [
    ("15 shared evaluation pools under both accounting rules (Table 6)", "experiments/tool_shared_pools_rescored/src", ["rescore.py"], ["experiments/tool_shared_pools_rescored/processed/mechanism_corrected_evaluation_rows.csv"]),
    ("exact long-run costs, least possible cost (Fig. 2, Eq. 5)", f"{MAIN}/src", ["exact.py"], [f"{MAIN}/results/exact.json"]),
    ("confirmatory comparison, 12 combinations (Fig. 3a)", f"{MAIN}/src", ["confirm.py", "test"], [f"{MAIN}/results/confirmatory.json"]),
    ("differences from all controls (Section 4.3)", f"{MAIN}/src", ["contrasts.py"], [f"{MAIN}/results/contrasts.json"]),
    ("running machines, summary (Fig. 3b and 3c)", f"{MAIN}/src", ["running_summary.py"], [f"{MAIN}/results/running.json"]),
    ("order of the rows of AI4I (Section 3.2)", f"{MAIN}/src", ["table_order.py"], [f"{MAIN}/results/table_order.json"]),
    ("seeded faults, first series (Tables 7 and 8)", "experiments/seeded_faults_1/src", ["inject.py", "summary"], ["experiments/seeded_faults_1/results/summary.json"]),
    ("seeded faults, second series (Tables 7 and 8)", "experiments/seeded_faults_2/src", ["inject2.py", "summary"], ["experiments/seeded_faults_2/results/summary.json"]),
    ("critical value of the bootstrap, multi-component repair (Fig. 5d)", "experiments/multi_component_repair/src", ["independent_bootstrap_replay.py"], ["experiments/multi_component_repair/metrics/independent_bootstrap_replay.json"]),
    ("thresholds in fleets with fixed and changing product types (Section S6)", "experiments/tool_product_types/src", ["fleet_types.py"], ["experiments/tool_product_types/results/fleet_types.json"]),
    ("published evaluator of another group (Section 5.1)", "experiments/external_evaluator/src", ["analyze_external.py"], ["experiments/external_evaluator/results/external.json"]),
]
LONG = [
    ("selections and costs of 300 replicates with a second program", f"{MAIN}/src", ["confirm.py", "recompute"], [f"{MAIN}/results/recompute.json"]),
    ("comparison under the mode-aware plan (Section S7)", f"{MODE}/src", ["analyze.py"], [f"{MODE}/results/primary.json", f"{MODE}/results/secondary.json"]),
]


def numbers(x, path=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from numbers(v, f"{path}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from numbers(v, f"{path}/{i}")
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        if not any(s in path for s in ("seconds", "time_s", "minutes")):
            yield path, float(x)


def content(data, name):
    if not name.endswith(".csv"):
        return json.loads(data)
    rows = list(csv.reader(io.StringIO(data.decode("utf-8"))))
    return [{k: float(v) if v.replace(".", "").replace("e", "").replace("-", "").replace("+", "").isdigit() else hash(v) for k, v in zip(rows[0], r)} for r in rows[1:]]


def same(old, new, name):
    a, b = dict(numbers(content(old, name))), dict(numbers(content(new, name)))
    if a.keys() != b.keys():
        return False, len(a), "different entries"
    worst = max((abs(a[k] - b[k]) / max(1e-9, abs(a[k])) for k in a if a[k] == a[k] or b[k] == b[k]), default=0.0)
    return worst <= 1e-6, len(a), f"largest relative difference {worst:.0e}"


def main():
    level = sys.argv[1] if len(sys.argv) > 1 else "main"
    jobs = QUICK + (MIDDLE if level != "quick" else []) + (LONG if level == "all" else [])
    jobs = [j for j in jobs if (R / j[1]).is_dir()]
    if level != "quick" and not (R / "data/ai4i2020.csv").exists():
        print("fetching AI4I from OpenML ...", flush=True)
        (R / "data").mkdir(exist_ok=True)
        subprocess.run([sys.executable, "stage0_data.py"], cwd=R / "code", check=True, stdout=subprocess.DEVNULL)
    env, failed = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"), 0
    for title, folder, args, files in jobs:
        keep = {f: (R / f).read_bytes() for f in files}
        t = time.time()
        r = subprocess.run([sys.executable, *args], cwd=R / folder, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
        ok, note = r.returncode == 0, ""
        for f, old in keep.items():
            if ok:
                good, n, text = same(old, (R / f).read_bytes(), f)
                ok, note = ok and good, note + f"; {n} numbers, {text}"
            (R / f).write_bytes(old)
        failed += not ok
        print(f"{'ok    ' if ok else 'FAILED'} {title} ({time.time() - t:.0f} s{note})", flush=True)
        if args == ["validate_rule.py"] or not ok:
            print("\n".join("       " + x for x in (r.stdout if r.returncode == 0 else r.stderr[-1500:]).rstrip().splitlines()), flush=True)
    shutil.rmtree(R / "evaluator/__pycache__", ignore_errors=True)
    print(f"{len(jobs) - failed} of {len(jobs)} checks passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
