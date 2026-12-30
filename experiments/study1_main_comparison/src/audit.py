"""Wear limits on running machines against their exact long-run cost and against both accounting rules (no learned model).

    python audit.py            results/audit.json
"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import exact as X
import running as G

LIMITS = [100, 120, 140, 160, 170, 180, 190, 200, 210, 220, 240]
WORLDS = 400


def one(seed):
    df, p, src = X.R.context()
    world = G.World(seed, p, src)
    rules, brain = [("wear_limit", g) for g in LIMITS], G.Brain(world, None, None)
    return [G.simulate(rules, brain, keep).tolist() for keep in (False, True)]


def main():
    with ProcessPoolExecutor(2) as ex:
        c = np.array(list(ex.map(one, range(2726000000, 2726000000 + WORLDS), chunksize=10)), float)      # world, version, limit, kind
    cycles, e = G.M * G.WINDOW, json.loads((X.RUN / "results/exact.json").read_text(encoding="utf-8"))
    out = {"worlds": WORLDS, "cycles": WORLDS * cycles}
    for r in X.RATIOS:
        o = {}
        for v, name in enumerate(("renewal", "stays")):
            cost = (X.P * c[:, v, :, 0] + X.K[r] * (c[:, v, :, 1] + c[:, v, :, 2])) / cycles
            o[name] = {str(g): {"running": float(cost[:, i].mean()), "se": float(cost[:, i].std(ddof=1) / WORLDS ** 0.5), "exact": e[str(r)]["by_wear_limit"][str(g)][name]} for i, g in enumerate(LIMITS)}
        out[str(r)] = o
        for name in ("renewal", "stays"):
            print(r, name, {g: "%+.2f (%.2f)" % (100 * (x["running"] / x["exact"] - 1), 100 * x["se"] / x["exact"]) for g, x in o[name].items()})
    (X.RUN / "results/audit.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
