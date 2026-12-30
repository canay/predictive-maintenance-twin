"""Items E1 and E3 of Amendment 1 to protocol V2: contrasts on running machines and distance of the two accounting rules to them.

    python running_summary.py [--partial]      results/running.json
"""
import json
import sys

import numpy as np

import exact as X

RUN, P, RATIOS, K = X.RUN, X.P, X.RATIOS, X.K
FAM = ["abs_top2", "signed_top", "signed_share", "wear_reset"]


def main():
    df, p, src = X.R.context()
    tools, w = [X.Tool(i, src) for i in range(3)], p["type_probs"]
    exact = json.loads((RUN / "results/exact.json").read_text(encoding="utf-8"))
    pools = {x["r"]: x for x in json.loads((RUN / "results/renewal_rows.json").read_text(encoding="utf-8")) if x["s"] == 0}
    reps = [json.loads(f.read_text(encoding="utf-8")) for f in sorted((RUN / "raw/running").glob("rep_*.json"))]
    n = len(reps)
    if n < 200 and "--partial" not in sys.argv:
        raise SystemExit(f"only {n} replicates")
    boot = np.random.default_rng(2722000002).integers(0, n, (10000, n))
    ci = lambda v: [float(v.mean()), *np.percentile(v[boot].mean(1), [2.5, 97.5]).tolist()]  # noqa: E731

    def pct(c, g):
        d = c - g
        return [float(100 * d.mean() / c.mean()), *np.percentile(100 * d[boot].mean(1) / c[boot].mean(1), [2.5, 97.5]).tolist(), int((d > 0).sum())]

    def ages(kind, h):
        if kind == "age_limit":
            return [min(h, len(t.n)) for t in tools]
        return [int(np.ceil(h / t.inc)) if h < 10 ** 6 else len(t.n) for t in tools]

    out = {"replicates": n, "cycles": reps[0]["cycles"], "shock_rate": float(np.mean([x["shock_rate"] for x in reps]))}
    for version, exact_kind in (("new_tool", "renewal"), ("tool_stays", "stays")):
        o = {"contrasts": {}, "levels": {}, "rules": {}, "events": {}, "oracles": {}}
        for ri, r in enumerate(RATIOS):
            k = K[r]
            count = lambda a, q=r: np.array([x[version][x["policies"][f"{q}|{a}"]] for x in reps], float)  # noqa: E731, B023
            cost = lambda a, q=r: (count(a, q) @ np.array([P, k, k])) / out["cycles"]  # noqa: E731, B023
            for i, f in enumerate(FAM):
                g = cost(f"gate|{i}")
                o["contrasts"][f"{r}|{f}"] = {c: pct(cost(b), g) for c, b in (("matched", f"matched|{i}"), ("wear", f"wear|{i}"), ("ungated", "ungated"), ("wear_limit", "wear_limit"), ("wear_limit_by_type", "wear_limit_by_type"))}
            limit = [pools[x["replicate"]]["h"]["wear_limit"][ri] for x in reps]
            ref = {q: np.array([X.rate(tools, w, ages("wear_limit", h), k, q) for h in limit]) for q in ("renewal", "mode_aware", "stays")}
            least, base = exact[str(r)][exact_kind]["least_cost"], cost("wear_limit")
            names = ["ungated", "fine"] + [f"{a}|{i}" for a in ("gate", "matched", "wear") for i in range(4)] + ["wear_limit", "wear_limit_by_type", "age_limit", "mode_aware_ungated", "mode_aware_gate|1", f"least_{exact_kind}"]
            pool = lambda a, q: np.array([pools[x["replicate"]][q][a.replace("mode_aware_ungated", "v1_ungated|-1").replace("mode_aware_gate", "v1_gate")][ri] for x in reps])  # noqa: E731, B023
            for a in names:
                run = cost(a) - base + ref[exact_kind]
                o["levels"][f"{r}|{a}"] = ci(100 * (run / least - 1))
                o["events"][f"{r}|{a}"] = (1000 * count(a).mean(0) / out["cycles"]).tolist()
                if version == "new_tool" and not a.startswith("least"):
                    for rule, q in (("renewal", "rate"), ("mode_aware", "aware")):
                        v = pool(a, q) - pool("wear_limit", q) + ref[rule]
                        d = 100 * (v[boot].mean(1) / run[boot].mean(1) - 1)
                        o["rules"][f"{r}|{a}|{rule}"] = [float(100 * (v.mean() / run.mean() - 1)), *np.percentile(d, [2.5, 97.5]).tolist()]
                        plain = pool(a, q)
                        o["rules"][f"{r}|{a}|{rule}|plain"] = float(100 * (plain.mean() / cost(a).mean() - 1))
            grid = np.stack([cost(f"knows_mode|{h}", 0) for h in (2, 3, 5, 8, 12, 16, 20, 24, 32, 40)])
            half = np.arange(n) % 2
            v = np.where(half == 0, grid[int(np.argmin(grid[:, half == 1].mean(1)))], grid[int(np.argmin(grid[:, half == 0].mean(1)))])
            o["oracles"][str(r)] = {"knows_mode": pct(cost("ungated"), v), "perfect": pct(cost("ungated"), cost("perfect", 0)), "threshold": int((2, 3, 5, 8, 12, 16, 20, 24, 32, 40)[int(np.argmin(grid.mean(1)))]),
                                    "ages_of_least_cost": pct(cost("ungated"), cost(f"least_{exact_kind}")), "mode_aware_selection": pct(cost("ungated"), cost("mode_aware_ungated"))}
        out[version] = o
        both = [q for q, x in o["contrasts"].items() if min(x["matched"][0], x["wear"][0]) > 0]
        print("==", version, n, "cheaper than both controls:", both, "| both intervals above zero:", [q for q, x in o["contrasts"].items() if min(x["matched"][1], x["wear"][1]) > 0])
        s = lambda x: f"{x[0]:+.2f} [{x[1]:+.2f},{x[2]:+.2f}]"  # noqa: E731
        for q, x in o["contrasts"].items():
            print(f"{q:16s}", {c: s(v) for c, v in x.items()})
        for r in RATIOS:
            print(r, "above the least cost", {a: s(o["levels"][f"{r}|{a}"]) for a in ("ungated", "gate|0", "gate|1", "gate|2", "gate|3", "matched|1", "wear|1", "wear_limit", "wear_limit_by_type", "age_limit", "mode_aware_ungated", f"least_{exact_kind}")})
            print(r, "oracles", {a: (s(v) if isinstance(v, list) else v) for a, v in o["oracles"][str(r)].items()})
            if version == "new_tool":
                print(r, "rule against running machines", {a: s(v) for a, v in o["rules"].items() if a.startswith(f"{r}|") and not a.endswith("plain") and a.split("|")[1] in ("ungated", "gate", "age_limit", "wear_limit_by_type", "mode_aware_ungated")})
                print(r, "   without the reference", {a: round(v, 2) for a, v in o["rules"].items() if a.startswith(f"{r}|") and a.endswith("plain") and a.split("|")[1] in ("ungated", "gate", "wear_limit")})
        print("events per 1000 at 10", {a: np.round(o["events"][f"10|{a}"], 2).tolist() for a in ("ungated", "gate|1", "matched|1", "wear|1", "wear_limit", "mode_aware_ungated")})
    (RUN / ("results/running.json" if n >= 200 else "results/running_partial.json")).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
