"""The present running machines once more, with one change: every machine keeps the product type of its first tool.

    python fixed_types.py run A B        replicates A to B-1, one file per replicate in raw/
    python fixed_types.py summary        results/fixed_types.json

Loads, temperatures, wear limits, models, thresholds, run-in and counted cycles are those of running.py. The run with a new type for every
tool is repeated as a check and must give the stored counts. Only the ungated policy is run, with the thresholds that the renewal rule and
the mode-aware rule chose. The simulation was added after the exact computation of fleet_types.py, to test it with the learned predictions.
"""
import json
import os
import sys
import time
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[1]
V2 = ROOT / "experiments/study1_main_comparison"
sys.path.insert(0, str(V2 / "src"))
import running as M  # noqa: E402  (sets one thread per process)
import numpy as np  # noqa: E402

RATIOS, COST, P = (5, 10, 20), {5: 5.5, 10: 10.5, 20: 20.5}, 1.1


class FixedTypes(M.World):
    """The same world, but a machine receives tools of one product type only."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.type = np.repeat(self.type[:, :1], self.type.shape[1], axis=1)
        self.inc, self.thr = M.R.r0.INC_BY_TYPE[self.type], M.R.r0.OSF_THR[self.type]


def one(r):
    t = time.perf_counter()
    old = json.loads((V2 / f"raw/running/rep_{r:03d}.json").read_text(encoding="utf-8"))
    names = [f"{q}|{a}" for q in RATIOS for a in ("ungated", "mode_aware_ungated")]
    rules = sorted({tuple(old["rules"][old["policies"][n]]) for n in names})
    df, p, src = M.R.context()
    tr = M.R.r0.gen_pool(M.R.BASE + 1000 + r, 400, p, src, False)
    life = M.R.HistGradientBoostingRegressor(max_iter=400, learning_rate=0.08, random_state=r)
    life.fit(np.vstack([e["X"] for e in tr]), np.concatenate([e["rul"] for e in tr]))
    out = {"replicate": r, "seed": old["seed"], "cycles": old["cycles"], "policies": {n: rules.index(tuple(old["rules"][old["policies"][n]])) for n in names}, "rules": [list(x) for x in rules]}
    for kind, world in (("a type for every tool", M.World(old["seed"], p, src)), ("one type per machine", FixedTypes(old["seed"], p, src))):
        brain = M.Brain(world, life, [])
        out[kind] = {name: M.simulate(rules, brain, keep).tolist() for name, keep in (("new_tool", False), ("tool_stays", True))}
        if kind == "one type per machine":
            out["machines by type"] = np.bincount(world.type[:, 0], minlength=3).tolist()
    for name in ("new_tool", "tool_stays"):
        for i, x in enumerate(rules):
            stored = old[name][next(j for j, y in enumerate(old["rules"]) if tuple(y) == x)]
            assert stored == out["a type for every tool"][name][i], (r, name, x)
    out["seconds"] = time.perf_counter() - t
    return out


def summary():
    rows = [json.loads(f.read_text(encoding="utf-8")) for f in sorted((RUN / "raw").glob("rep_*.json"))]
    assert [x["replicate"] for x in rows] == list(range(len(rows)))
    boot = np.random.default_rng(271232).integers(0, len(rows), (10000, len(rows)))
    exact = json.loads((RUN / "results/fleet_types.json").read_text(encoding="utf-8"))
    out = {"replicates": len(rows), "machines by type": np.sum([x["machines by type"] for x in rows], axis=0).tolist(), "saving of the mode-aware choice [%]": {}}
    for kind in ("a type for every tool", "one type per machine"):
        for name in ("new_tool", "tool_stays"):
            for q in RATIOS:
                a, b = (np.array([(P * c[0] + COST[q] * (c[1] + c[2])) / x["cycles"] for x in rows for c in [x[kind][name][x["policies"][f"{q}|{n}"]]]]) for n in ("ungated", "mode_aware_ungated"))
                v = {"mean": float(100 * (a - b).mean() / a.mean()), "ci": np.percentile(100 * (a - b)[boot].mean(1) / a[boot].mean(1), [2.5, 97.5]).tolist()}
                if name == "new_tool":
                    v["expected by the exact computation"] = exact[str(q)]["expected_saving_of_the_mode_aware_choice"]["present"][kind]["cycles 151 to 650"]
                out["saving of the mode-aware choice [%]"][f"{kind}|{name}|{q}"] = v
                print(f"{kind:22s} {name:10s} {q:2d}  {v['mean']:+.2f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}]", f"expected {v['expected by the exact computation']:+.2f}" if name == "new_tool" else "")
    print(out["replicates"], out["machines by type"])
    (RUN / "results/fixed_types.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary()
    else:
        (RUN / "raw").mkdir(exist_ok=True)
        for r in range(int(sys.argv[2]), int(sys.argv[3])):
            f = RUN / f"raw/rep_{r:03d}.json"
            if not f.is_file():
                x = one(r)
                f.with_suffix(".tmp").write_text(json.dumps(x) + "\n", encoding="utf-8", newline="\n")
                os.replace(f.with_suffix(".tmp"), f)
                print(r, f"{x['seconds']:.0f}s", flush=True)
