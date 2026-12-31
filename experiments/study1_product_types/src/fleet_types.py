"""Why did the thresholds of the mode-aware rule cost less in the earlier running machines? Exact expected costs, no simulation.

    python fleet_types.py            results/fleet_types.json

The earlier machines kept one product type for the whole run and were counted from their first cycle. The present machines draw a type for
every new tool and are counted after a run-in. For both fleets this program computes the expected cost of every threshold from the failure
rules and averages it over the thresholds that the replicates really chose with both accounting rules. The learned prediction is replaced by
the expected remaining life to a failure by wear, given type, age, and survival. The computation was made after the simulations and explains them.

Two methods must agree: a renewal equation over the starts of tools and a forward recursion over the ages of the tools.
"""
import json
import sys
from pathlib import Path

import numpy as np

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[1]
V2 = ROOT / "experiments/study1_main_comparison"
OLD = ROOT / "experiments/study1_rule_audit"
V1 = ROOT / "experiments/study1_first_replicates"
sys.path.insert(0, str(V2 / "src"))
import exact as E  # noqa: E402

N, H = 650, [2, 3, 5, 8, 12, 16, 20, 24, 32, 40]
WINDOWS = {"cycles 1 to 500": (1, 501), "cycles 151 to 650": (151, 651)}


def remaining_life(t):
    """Expected cycles to the next failure by wear for a tool that is alive after n cycles, shocks left out as in the training data."""
    alive = np.r_[1.0, t.U * np.cumprod(1 - t.o)]
    return np.array([alive[i:].sum() / alive[i] if alive[i] > 0 else 0.0 for i in range(len(t.n) + 1)])


def age_of(life, h):
    """First age at which the expected remaining life is at most h."""
    return max(1, int(np.argmax(life <= h)) if (life <= h).any() else len(life) - 1)


def law(t, m, k):
    """Probability of the end of a tool in cycle n and the expected cost of this end, for replacement after m cycles."""
    m = min(m, len(t.n))
    f, c = np.zeros(N + 1), np.zeros(N + 1)
    q = t.S[:m] - t.S[1:m + 1]
    f[1:m + 1], c[1:m + 1] = q, q * k
    f[m] += t.S[m]
    c[m] += t.S[m] * E.P
    assert abs(f.sum() - 1) < 1e-12
    return f, c


def by_starts(f, c):
    """Expected cost of the cycles 1 to N of a machine that starts with a new tool (renewal equation)."""
    u = np.zeros(N + 1)
    u[0] = 1.0
    for n in range(1, N + 1):
        u[n] = f[1:n + 1] @ u[n - 1::-1][:n]
    return np.array([0.0] + [c[1:n + 1] @ u[n - 1::-1][:n] for n in range(1, N + 1)])


def by_ages(tools, share, ages, k):
    """The same cost from the probabilities of type and age of the tool in the machine; share draws the type of every new tool."""
    p = [np.zeros(len(t.n) + 1) for t in tools]
    for j, q in enumerate(share):
        p[j][0] = q
    out = np.zeros(N + 1)
    for n in range(1, N + 1):
        fresh, new = 0.0, [np.zeros_like(x) for x in p]
        for j, t in enumerate(tools):
            m = min(ages[j], len(t.n))
            for a in np.flatnonzero(p[j]):
                live = t.S[a + 1] / t.S[a]
                out[n] += p[j][a] * (1 - live) * k
                fresh += p[j][a] * (1 - live)
                if a + 1 == m:
                    out[n] += p[j][a] * live * E.P
                    fresh += p[j][a] * live
                elif live > 0:
                    new[j][a + 1] += p[j][a] * live
        for j, q in enumerate(share):
            new[j][0] += q * fresh
        p = new
    return out


def chosen(folder, first, second, tail):
    """Thresholds of the ungated policy chosen with the renewal rule and with the mode-aware rule, one pair per replicate."""
    rows = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(folder.glob("rep_*.json"))]
    return {r: [(x["rules"][x["policies"][f"{r}|{first}{tail}"]][1], x["rules"][x["policies"][f"{r}|{second}{tail}"]][1]) for x in rows] for r in E.RATIOS}


def observed(folder, first, second, tail, cycles):
    """Paired cost difference of the two choices on the simulated machines, in percent of the choice with the renewal rule."""
    rows = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(folder.glob("rep_*.json"))]
    boot = np.random.default_rng(271231).integers(0, len(rows), (10000, len(rows)))
    out = {}
    for r in E.RATIOS:
        k = E.K[r]

        def cost(x, name):
            e = np.array(x["new_tool"][x["policies"][f"{r}|{name}{tail}"]], float)
            e = e.sum(0) if e.ndim == 2 else e
            return (E.P * e[0] + k * (e[1] + e[2])) / cycles(x)

        a, b = (np.array([cost(x, name) for x in rows]) for name in (first, second))
        out[r] = {"mean": float(100 * (a - b).mean() / a.mean()), "ci": np.percentile(100 * (a - b)[boot].mean(1) / a[boot].mean(1), [2.5, 97.5]).tolist()}
    return out


def reference_bias():
    """The earlier comparison took its reference from the pools of one replicate, by product type. Ratios of few episodes are too high on average.

    The bias is measured among replicates with the same threshold, so that the weights of different policies do not enter, and averaged over the replicates.
    """
    share, out = np.array([24, 12, 4]) / 40, {}
    acc = {(r, a): {} for r in E.RATIOS for a in (0, 6)}                                           # ungated policy, chosen with the mode-aware and with the renewal rule
    for i in range(100):
        z = np.load(V1 / f"raw/scenario_0/rep_{i:03d}.npz")
        act, life, inc = z["act_ev"].astype(int), z["T_ev"].astype(int), z["inc_ev"].astype(int)
        for n, row in enumerate(z["rec"].tolist()):
            cell, ratio, arm, h = row[0], row[1], row[2], row[5]
            if cell == 0 and (ratio, arm) in acc:
                on = act[n] >= 0
                c = np.array([E.P * on[inc == q].sum() + E.K[ratio] * (~on[inc == q]).sum() for q in (2, 3, 5)])
                d = np.array([np.where(on, act[n] + 1, life)[inc == q].sum() for q in (2, 3, 5)])
                acc[ratio, arm].setdefault(h, []).append((float(share @ (c / d)), c, d))
    for (r, a), groups in acc.items():
        big = {h: g for h, g in groups.items() if len(g) >= 10}
        bias = {h: 100 * (np.mean([x[0] for x in g]) / (share @ (sum(x[1] for x in g) / sum(x[2] for x in g))) - 1) for h, g in big.items()}
        n = sum(len(g) for g in big.values())
        out[f"{r}|{'mode-aware' if a == 0 else 'renewal'} choice"] = {"bias [%]": float(sum(len(big[h]) * b for h, b in bias.items()) / n), "replicates": n, "by threshold": {str(h): float(b) for h, b in sorted(bias.items())},
                                                                      "mean reference": float(np.mean([x[0] for g in groups.values() for x in g]))}
    return out


def shocks():
    """Failures by a shock per 1,000 cycles under the ungated policy (cost ratio 10, mode-aware choice), in the evaluation pools and on the earlier machines.

    The rates of the product types are weighted by the machines of the earlier fleet. Standard errors over replicates; the pools of one replicate are joined over all replicates.
    """
    share = np.array([24, 12, 4]) / 40
    count, cycles, single, machines = np.zeros(3), np.zeros(3), [], []
    for i in range(100):
        z = np.load(V1 / f"raw/scenario_0/rep_{i:03d}.npz")
        act, life, inc, shock = z["act_ev"].astype(int), z["T_ev"].astype(int), z["inc_ev"].astype(int), z["mode_ev"] >= 2
        n = next(k for k, row in enumerate(z["rec"].tolist()) if row[0] == 0 and row[1] == 10 and row[2] == 0)
        on = act[n] >= 0
        c = np.array([(~on & shock)[inc == q].sum() for q in (2, 3, 5)])
        d = np.array([np.where(on, act[n] + 1, life)[inc == q].sum() for q in (2, 3, 5)])
        count, cycles = count + c, cycles + d
        single.append(1000 * float(share @ (c / d)))
        x = json.loads((OLD / f"raw/closed_loop/rep_{i:03d}.json").read_text(encoding="utf-8"))
        machines.append(1000 * np.array(x["new_tool"][x["policies"]["10|ungated|-1"]]).sum(0)[2] / 20000)
    return {"evaluation pools": [1000 * float(share @ (count / cycles)), float(np.std(single, ddof=1) / 10)], "earlier machines": [float(np.mean(machines)), float(np.std(machines, ddof=1) / 10)]}


def main():
    _, p, src = E.R.context()
    tools, v = [E.Tool(i, src) for i in range(3)], np.array(p["type_probs"])
    fixed = np.array([24, 12, 4]) / 40                                                             # machines of the types L, M, H in the earlier fleet
    life = [remaining_life(t) for t in tools]
    ages = {h: [age_of(x, h) for x in life] for h in H}
    pairs = {"earlier": chosen(OLD / "raw/closed_loop", "ungated_origsel", "ungated", "|-1"), "present": chosen(V2 / "raw/running", "ungated", "mode_aware_ungated", "")}
    seen = {"earlier": observed(OLD / "raw/closed_loop", "ungated_origsel", "ungated", "|-1", lambda x: 40 * 500),
            "present": observed(V2 / "raw/running", "ungated", "mode_aware_ungated", "", lambda x: x["cycles"])}
    out = {"type_shares": v.tolist(), "ages_at_threshold": {str(h): a for h, a in ages.items()}, "replicates": {a: len(b[5]) for a, b in pairs.items()}, "largest_gap_between_methods": 0.0}
    for r in E.RATIOS:
        k, level = E.K[r], {}
        for h in H:
            L = [law(t, m, k) for t, m in zip(tools, ages[h])]
            fleet = {"one type per machine": sum(q * by_starts(*x) for q, x in zip(fixed, L)), "a type for every tool": by_starts(sum(q * x[0] for q, x in zip(v, L)), sum(q * x[1] for q, x in zip(v, L)))}
            if h in (8, 16, 40):                                                                   # second method
                again = {"one type per machine": sum(q * by_ages([t], [1.0], [m], k) for q, t, m in zip(fixed, tools, ages[h])), "a type for every tool": by_ages(tools, v, ages[h], k)}
                gap = max(float(np.abs(fleet[a] - again[a]).max()) for a in fleet)
                assert gap < 1e-12, gap
                out["largest_gap_between_methods"] = max(out["largest_gap_between_methods"], gap)
            x = np.array([t.renewal(m, k) for t, m in zip(tools, ages[h])])
            level[h] = {"one type per machine": {"long run": float(fixed @ (x[:, 0] / x[:, 1]))}, "a type for every tool": {"long run": float(v @ x[:, 0] / (v @ x[:, 1]))}}
            for a, c in fleet.items():
                assert abs(c[600:].mean() / level[h][a]["long run"] - 1) < 2e-4                    # the run-in has died out
                level[h][a].update({w: float(c[i:j].mean()) for w, (i, j) in WINDOWS.items()})
        o = {"cost": {str(h): level[h] for h in H}, "best_threshold": {}, "expected_saving_of_the_mode_aware_choice": {}, "simulated_saving_of_the_mode_aware_choice": {a: seen[a][r] for a in seen}, "mean_threshold": {}}
        for a in ("one type per machine", "a type for every tool"):
            o["best_threshold"][a] = {w: min(H, key=lambda h: level[h][a][w]) for w in ("long run", *WINDOWS)}  # noqa: B023
        for g, q in pairs.items():
            o["mean_threshold"][g] = {"renewal rule": float(np.mean([a for a, _ in q[r]])), "mode-aware rule": float(np.mean([b for _, b in q[r]])), "share of renewal choices of 32 or 40": float(np.mean([a >= 32 for a, _ in q[r]]))}
            o["expected_saving_of_the_mode_aware_choice"][g] = {a: {w: float(100 * (1 - np.mean([level[y][a][w] for _, y in q[r]]) / np.mean([level[x][a][w] for x, _ in q[r]]))) for w in ("long run", *WINDOWS)}
                                                                for a in ("one type per machine", "a type for every tool")}
        out[str(r)] = o
        e, s = o["expected_saving_of_the_mode_aware_choice"], o["simulated_saving_of_the_mode_aware_choice"]
        print(f"ratio {r}: earlier machines expected {e['earlier']['one type per machine']['cycles 1 to 500']:+.2f}%, simulated {s['earlier']['mean']:+.2f}% [{s['earlier']['ci'][0]:+.2f}, {s['earlier']['ci'][1]:+.2f}];"
              f" present machines expected {e['present']['a type for every tool']['cycles 151 to 650']:+.2f}%, simulated {s['present']['mean']:+.2f}% [{s['present']['ci'][0]:+.2f}, {s['present']['ci'][1]:+.2f}]")
        print("   best threshold", o["best_threshold"], " thresholds", o["mean_threshold"])
        print("   cost of 40 cycles above the best, long run:", {a: round(100 * (level[40][a]["long run"] / min(level[h][a]["long run"] for h in H) - 1), 2) for a in o["best_threshold"]})
    start = [100 * (out[str(r)]["cost"][str(h)]["one type per machine"]["cycles 1 to 500"] / out[str(r)]["cost"][str(h)]["one type per machine"]["long run"] - 1) for r in E.RATIOS for h in (8, 12, 16, 20)]
    y = np.array([t.renewal(m, 1.0)[1] for t, m in zip(tools, ages[40])])
    out["share of the operating time with tools of type H at a threshold of 40 cycles"] = {"one type per machine": float(fixed[2]), "a type for every tool": float(v[2] * y[2] / (v @ y))}
    print("time with tools of type H at 40 cycles:", out["share of the operating time with tools of type H at a threshold of 40 cycles"])
    out["level_of_the_earlier_machines"] = {"start with new tools, thresholds 8 to 20 [%]": [min(start), max(start)], "reference from single replicates too high by [%]": reference_bias()}
    s = shocks()
    parts = {}
    rows = [json.loads(x.read_text(encoding="utf-8")) for x in sorted((OLD / "raw/closed_loop").glob("rep_*.json"))]
    for r in E.RATIOS:
        for i, (choice, name) in enumerate((("renewal", "ungated_origsel"), ("mode-aware", "ungated"))):
            e = np.mean([np.array(x["new_tool"][x["policies"][f"{r}|{name}|-1"]]).sum(0) for x in rows], axis=0) / 20000
            ref = out["level_of_the_earlier_machines"]["reference from single replicates too high by [%]"][f"{r}|{choice} choice"]
            total = 100 * (ref["mean reference"] / (E.P * e[0] + E.K[r] * (e[1] + e[2])) - 1)
            c = out[str(r)]["cost"]
            begin = 100 * (1 - np.mean([c[str(q[i])]["one type per machine"]["cycles 1 to 500"] for q in pairs["earlier"][r]]) / np.mean([c[str(q[i])]["one type per machine"]["long run"] for q in pairs["earlier"][r]]))
            parts[f"{r}|{choice} choice"] = {"renewal rule above the machines [%]": float(total), "start with new tools [%]": float(begin), "small samples [%]": ref["bias [%]"], "rest [%]": float(total - begin - ref["bias [%]"])}
    rel = 100 * (sum((v[1] / v[0]) ** 2 for v in s.values())) ** 0.5
    out["level_of_the_earlier_machines"].update({"parts": parts, "shocks per 1000 cycles": s, "standard error of the ratio of both shock rates [%]": float(rel),
                                                 "shock rate of the pools above that of the machines [%]": float(100 * (s["evaluation pools"][0] / s["earlier machines"][0] - 1))})
    for k, v in parts.items():
        print("   gap", k, {a: round(b, 2) for a, b in v.items()})
    print("   shocks per 1000 cycles", {a: [round(b, 3) for b in v] for a, v in s.items()}, "standard error of their ratio [%]", round(rel, 2), "pools above machines [%]", round(100 * (s["evaluation pools"][0] / s["earlier machines"][0] - 1), 2))
    print("largest gap between the two methods", out["largest_gap_between_methods"])
    (RUN / "results").mkdir(exist_ok=True)
    (RUN / "results/fleet_types.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
