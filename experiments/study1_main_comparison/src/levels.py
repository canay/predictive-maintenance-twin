"""Item E3 of Amendment 1 to protocol V2: cost of the policies above the least possible long-run cost, with the exact cost of the chosen wear limit as reference.

    python levels.py           results/levels.json
"""
import json
from pathlib import Path

import numpy as np

import exact as X

RUN, ROOT = X.RUN, X.ROOT
P, RATIOS, K = X.P, X.RATIOS, X.K
ARMS = ["ungated", "fine"] + [f"{a}|{f}" for a in ("gate", "matched", "wear", "shuffled") for f in range(4)] + ["wear_limit", "wear_limit_by_type", "age_limit", "v1_ungated|-1"]


def interval(v, boot):
    return [float(v.mean()), *np.percentile(v[boot].mean(1), [2.5, 97.5]).tolist()]


def main():
    df, p, src = X.R.context()
    w = p["type_probs"]
    rows, out = json.loads((RUN / "results/renewal_rows.json").read_text(encoding="utf-8")), {}
    for s in (0, 1, 2):
        keep = 1.0 if s == 0 else json.loads((ROOT / f"experiments/study1_first_replicates/decision/scenario_{s}.json").read_text(encoding="utf-8"))["q"]
        tools = [X.Tool(i, src, keep) for i in range(3)]
        q = [x for x in rows if x["s"] == s]
        boot = np.random.default_rng(2722000002).integers(0, len(q), (10000, len(q)))
        o = {"replicates": len(q), "keep": keep, "shock_rate": tools[0].shock_rate, "share_wear": float(sum(a * (t.twf.sum() + t.osf.sum()) for a, t in zip(w, tools)))}
        for ri, r in enumerate(RATIOS):
            k = K[r]
            least, ages = X.best(tools, w, k, "renewal")
            m_ages = X.best(tools, w, k, "mode_aware")[1]
            limit = lambda g: X.rate(tools, w, [int(np.ceil(g / t.inc)) if g < 10 ** 6 else len(t.n) for t in tools], k, "renewal")  # noqa: E731, B023
            cache = {}
            ref = np.array([cache.setdefault(x["h"]["wear_limit"][ri], limit(x["h"]["wear_limit"][ri])) for x in q])
            pool = np.array([x["rate"]["wear_limit"][ri] for x in q])
            t = {"least_cost": least, "ages": ages, "never": 100 * (X.rate(tools, w, [len(z.n) for z in tools], k, "renewal") / least - 1),
                 "mode_aware_overstatement": 100 * (X.rate(tools, w, ages, k, "mode_aware") / least - 1), "loss_of_mode_aware_ages": 100 * (X.rate(tools, w, m_ages, k, "renewal") / least - 1),
                 "pool_minus_exact": interval(100 * (pool - ref) / least, boot), "policies": {}}
            for a in ARMS:
                v = np.array([x["rate"][a][ri] for x in q]) - pool + ref
                t["policies"][a] = interval(100 * (v / least - 1), boot)
            o[str(r)] = t
        out[str(s)] = o
        print("== scenario", s, {a: round(o[a], 4) for a in ("keep", "shock_rate", "share_wear")})
        for r in RATIOS:
            t = o[str(r)]
            print(r, {a: (round(t[a], 5) if isinstance(t[a], float) else np.round(t[a], 2).tolist()) for a in ("least_cost", "ages", "never", "mode_aware_overstatement", "loss_of_mode_aware_ages", "pool_minus_exact")})
            print("   ", {a: "%.2f [%.2f, %.2f]" % tuple(v) for a, v in t["policies"].items() if a in ("ungated", "fine", "gate|0", "gate|1", "gate|2", "gate|3", "matched|1", "wear|1", "wear|3", "wear_limit", "wear_limit_by_type", "age_limit", "v1_ungated|-1")})
    (RUN / "results/levels.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
