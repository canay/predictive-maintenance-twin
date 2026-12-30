"""All differences of the V2 replicates as in the confirmatory analysis: mean paired difference divided by the mean cost of the control.

    python contrasts.py            results/contrasts.json
"""
import json
from pathlib import Path

import numpy as np

RUN = Path(__file__).resolve().parents[1]
RATIOS, FAM = (5, 10, 20), ["abs_top2", "signed_top", "signed_share", "wear_reset"]
PER_FAMILY = ("matched", "wear", "shuffled", "shuffled_same", "episode_shuffled")
COMMON = ("ungated", "fine", "wear_limit", "wear_limit_by_type", "age_limit")


def main():
    rows, out = json.loads((RUN / "results/renewal_rows.json").read_text(encoding="utf-8")), {}
    for s in (0, 1, 2):
        q = [x for x in rows if x["s"] == s]
        n = len(q)
        boot = np.random.default_rng(2722000002).integers(0, n, (10000, n))

        def pct(c, g):
            d = c - g                                                  # noqa: B023
            z = d.mean() / d.std(ddof=1) if d.std(ddof=1) > 0 else 0.0
            bz = d[boot].mean(1) / np.maximum(d[boot].std(1, ddof=1), 1e-300)
            return {"percent": float(100 * d.mean() / c.mean()), "ci": np.percentile(100 * d[boot].mean(1) / c[boot].mean(1), [2.5, 97.5]).tolist(), "cheaper": int((d > 0).sum()), "equal": int((d == 0).sum()),
                    "dz": float(z), "dz_ci": np.percentile(bz, [2.5, 97.5]).tolist()}

        o = {"replicates": n, "gates": {}, "against_ungated": {}, "aware": {}, "settings": {}, "by_type": {}}
        for ri, r in enumerate(RATIOS):
            g = lambda a, k="rate": np.array([x[k][a][ri] for x in q])  # noqa: E731, B023
            for i, f in enumerate(FAM):
                o["gates"][f"{r}|{f}"] = {c: pct(g(f"{c}|{i}" if c in PER_FAMILY else c), g(f"gate|{i}")) for c in PER_FAMILY + COMMON}
                o["aware"][f"{r}|{f}"] = {c: pct(g(f"{c}|{i}" if c in PER_FAMILY else c, "aware"), g(f"gate|{i}", "aware")) for c in ("matched", "wear", "ungated")}
                o["aware"][f"{r}|{f}"]["ungated, chosen by the rule"] = pct(g("v1_ungated|-1", "aware"), g(f"v1_gate|{i}", "aware"))
            for a in ("fine", "wear|0", "wear|1", "wear|2", "wear|3", "wear_limit", "wear_limit_by_type", "age_limit", "v1_ungated|-1"):
                o["against_ungated"][f"{r}|{a}"] = pct(g("ungated"), g(a))
            for a in ("ungated", "fine", "wear_limit", "age_limit", "v1_ungated|-1", "v1_gate|1") + tuple(f"{b}|{i}" for b in ("gate", "matched", "wear", "shuffled") for i in range(4)):
                h = np.array([np.nan if x["h"][a][ri] is None else x["h"][a][ri] for x in q], float)
                o["settings"][f"{r}|{a}"] = {"mean_h": float(np.nanmean(np.minimum(h, 1000))), "median_h": float(np.nanmedian(h)), "actions": float(np.mean([x["n"][a][ri] for x in q])), "rate": float(g(a).mean()), "aware": float(g(a, "aware").mean())}
            o["by_type"][str(r)] = np.median([x["by_type"][ri] for x in q], axis=0).tolist()
        out[str(s)] = o
        f3 = lambda x: f"{x['percent']:+.2f} [{x['ci'][0]:+.2f},{x['ci'][1]:+.2f}]"  # noqa: E731
        print("== scenario", s, n)
        for k, v in o["gates"].items():
            print(f"{k:16s}", {c: f3(x) for c, x in v.items() if c in ("ungated", "shuffled", "episode_shuffled", "wear_limit")}, "| aware", {c: f"{x['percent']:+.2f}" for c, x in o["aware"][k].items()})
        print({k: f3(v) for k, v in o["against_ungated"].items() if k.split("|")[1] in ("wear_limit", "wear_limit_by_type", "age_limit", "v1_ungated", "fine")})
    (RUN / "results/contrasts.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
