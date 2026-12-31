"""Score the 15 shared evaluation pools under both accounting rules again (Table 6).

    python rescore.py                     writes ../processed/mechanism_corrected_evaluation_rows.csv

run_mechanism_audit.py is the program as it was run. It first compares files that are not public, so this script calls its scoring functions directly and
loads every pool of episodes only once. The pools and the votes of the gates are in ../../tool_shared_pools/raw.
"""
import run_mechanism_audit as m

import numpy as np

NON_TARGET = ("HDF", "PWF", "RNF")


def main():
    rows = sorted(m.read_csv(m.E5 / "processed/family_evaluation_rows.csv"), key=lambda r: int(r["evaluation_seed"]))
    seed, out, worst = None, [], 0.0
    for row in rows:
        if int(row["evaluation_seed"]) != seed:
            seed = int(row["evaluation_seed"])
            z, mask = ({k: f[k] for k in f.files} for f in (np.load(p, allow_pickle=False) for p in m.pool_paths(seed, "evaluation")))
            gates, cache = {}, {}
        name, ratio = row["config_id"], int(row["ratio"])
        if name not in gates:
            gates[name] = m.gate_vector(mask, name)
        item = {"validation_seed": int(row["validation_seed"]), "evaluation_seed": seed, "ratio": ratio, "family": row["family"], "config_id": name,
                "h": int(row["h"]), "ungated_h": int(row["ungated_h"]), "matched_h": int(row["matched_h"])}
        values = {}
        for arm, h, gate in (("gate", item["h"], name), ("ungated", item["ungated_h"], None), ("matched", item["matched_h"], None)):
            for rule in ("LEGACY", "S1_PRIMARY"):               # the renewal rule and the mode-aware rule
                key = (rule, ratio, h, gate)
                if key not in cache:
                    cache[key] = m.evaluate(z, mask, h, ratio, gates[gate] if gate else None, rule)
            worst = max(worst, abs(float(cache["LEGACY", ratio, h, gate]["cost_rate"]) - float(row[f"{arm}_cost_rate"])))
            values[arm] = cache["S1_PRIMARY", ratio, h, gate]
            item.update(m.flatten_metrics(arm, values[arm], diagnostics=True))
        for arm in values:
            item[f"formerly_miscredited_non_target_actions_{arm}"] = sum(values[arm]["actions_by_mode"][x] for x in NON_TARGET)
        out.append(item)
    assert worst < 1e-12, worst
    m.atomic_csv(m.RUN / "processed/mechanism_corrected_evaluation_rows.csv", out)
    print(len(out), "rows; renewal rule against the stored costs of the shared evaluation pools: largest difference", worst)


if __name__ == "__main__":
    main()
