"""Summary of item N9: cost per cycle in the closed loop next to both accounting rules, and all differences of V1.

    python closed_loop_summary.py            results/closed_loop.json
"""
import json
from pathlib import Path

import numpy as np

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[1]
RAW = ROOT / "experiments/study1_first_replicates/raw/scenario_0"
RATIOS, P, N = (5, 10, 20), 1.1, 500
MACHINES = np.array([24, 12, 4])
FAMILIES = ["abs_top2", "signed_top", "signed_share", "wear_reset"]
ARMS = ["ungated", "fine", "gate", "matched", "wear", "permuted", "ungated_origsel", "gate_origsel", "ungated_corrsel", "gate_corrsel"]


def stored_rates(r):
    """Cost per cycle under both accounting rules on the stored evaluation pool, weighted to the machine types of the closed loop.

    Every type contributes its cost per cycle of that type; the weights are the machines of the closed loop.
    """
    z = np.load(RAW / f"rep_{r:03d}.npz")
    rec, act, T, aff, inc = z["rec"], z["act_ev"].astype(int), z["T_ev"].astype(int), z["mode_ev"] < 2, z["inc_ev"].astype(int)
    out = {}
    for i, (cell, ratio, arm, fam) in enumerate(rec[:, :4].tolist()):
        if cell != 0 or ARMS[arm] in ("permuted", "ungated_corrsel", "gate_corrsel"):
            continue
        k, a = ratio + 0.5, act[i]
        on = a >= 0
        rates = []
        for good in (on & aff, on):                                    # corrected rule, original rule
            v = 0.0
            for q, w in zip((2, 3, 5), MACHINES / 40):
                m = inc == q
                v += w * float((P * on[m].sum() + k * (~good[m]).sum()) / np.where(good, a + 1, T)[m].sum())
            rates.append(v)
        out[f"{ratio}|{ARMS[arm]}|{fam}"] = rates
    return out


def main():
    rows = [json.loads(f.read_text(encoding="utf-8")) for f in sorted((RUN / "raw/closed_loop").glob("rep_*.json"))]
    rows = [x for i, x in enumerate(rows) if x["replicate"] == i]      # complete in the order of the numbers
    n = len(rows)
    boot = np.random.default_rng(271001).integers(0, n, (10000, n))
    stored = [stored_rates(x["replicate"]) for x in rows]

    def cost(x, version, key):
        c = np.array(x[version][x["policies"][key]]).sum(axis=0)       # actions, failures by wear, other failures
        k = int(key.split("|")[0]) + 0.5
        return float((P * c[0] + k * (c[1] + c[2])) / (40 * N))

    def pct(c, g):
        v = 100 * (np.asarray(c) - np.asarray(g)) / np.asarray(c)
        return {"mean": float(v.mean()), "ci": np.percentile(v[boot].mean(1), [2.5, 97.5]).tolist(), "better": int((v > 0).sum())}

    out = {"replicates": n, "machine_cycles_per_policy": 40 * N * n}
    for version in ("new_tool", "tool_stays"):
        o = {"cost": {}, "contrasts": {}, "events": {}}
        for r in RATIOS:
            get = lambda a, f=-1: [cost(x, version, f"{r}|{a}|{f}") for x in rows]  # noqa: E731, B023
            for a, f in [("ungated", -1), ("fine", -1), ("ungated_origsel", -1), ("wear_limit", -1), ("age_limit", -1), ("wear_limit_by_type", -1)] + [(a, f) for a in ("gate", "matched", "wear", "gate_origsel") for f in range(4)]:
                key = f"{r}|{a}|{f}"
                e = np.array([np.array(x[version][x["policies"][key]]).sum(axis=0) for x in rows]).mean(axis=0) / (40 * N) * 1000
                o["events"][key] = {"replacements": float(e[0]), "wear_failures": float(e[1]), "other_failures": float(e[2])}
                o["cost"][key] = {"closed_loop": float(np.mean(get(a, f)))}
                if key in stored[0]:
                    o["cost"][key].update(corrected=float(np.mean([s[key][0] for s in stored])), original=float(np.mean([s[key][1] for s in stored])))
            for f in range(4):
                g = get("gate", f)
                o["contrasts"][f"{r}|{FAMILIES[f]}"] = {c: pct(get(c, f if c in ("matched", "wear") else -1), g) for c in ("matched", "wear", "ungated", "fine", "wear_limit", "wear_limit_by_type", "age_limit")}
            o["contrasts"][f"{r}|selection"] = {"ungated: original minus corrected selection": pct(get("ungated_origsel"), get("ungated")),
                                                **{f"{FAMILIES[f]} against ungated, both with the original selection": pct(get("ungated_origsel"), get("gate_origsel", f)) for f in range(4)}}
            o["contrasts"][f"{r}|rules"] = {a: pct(get("ungated"), get(a)) for a in ("wear_limit", "wear_limit_by_type", "age_limit", "fine")}
            o["contrasts"][f"{r}|rules"]["wear60"] = pct(get("ungated"), get("wear", 1))
        keys = [k for k in o["contrasts"] if k.split("|")[1] in FAMILIES]
        o["cheaper_than_both"] = [k for k in keys if o["contrasts"][k]["matched"]["mean"] > 0 and o["contrasts"][k]["wear"]["mean"] > 0]
        for rule in ("corrected", "original"):
            gap = [100 * (v[rule] / v["closed_loop"] - 1) for v in o["cost"].values() if rule in v]
            o[f"{rule}_rule_gap_percent"] = {"min": min(gap), "max": max(gap), "mean": float(np.mean(gap))}
        out[version] = o
    (RUN / "results/closed_loop.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    f = lambda x: f"{x['mean']:+.2f} [{x['ci'][0]:+.2f},{x['ci'][1]:+.2f}]"  # noqa: E731
    print("replicates", n)
    for version in ("new_tool", "tool_stays"):
        o = out[version]
        print("==", version, "corrected rule", o["corrected_rule_gap_percent"], "original rule", o["original_rule_gap_percent"], "cheaper than both", o["cheaper_than_both"])
        for k, v in o["contrasts"].items():
            print(k, {a: f(b) for a, b in v.items()})
        for k in ("10|ungated|-1", "10|gate|1", "10|wear_limit_by_type|-1", "10|ungated_origsel|-1"):
            print(k, {a: round(b, 4) for a, b in o["cost"][k].items()}, {a: round(b, 2) for a, b in o["events"][k].items()})


if __name__ == "__main__":
    main()
