"""Long-run cost of replacement ages from the failure rules, without simulation, and the least cost of any policy that cannot see the future.

    python exact.py            results/exact.json

Loads are independent draws from the AI4I records. Given the type of a tool and its survival, only its age carries information about the coming failure.
A replacement age per type is therefore optimal among all policies without knowledge of the future.
"""
import json
import sys
from pathlib import Path

import numpy as np

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[1]
sys.path.insert(0, str(ROOT / "experiments/study1_first_replicates/src"))
import run_r1 as R  # noqa: E402

P, RATIOS, K = 1.1, (5, 10, 20), {5: 5.5, 10: 10.5, 20: 20.5}
TYPES = ("L", "M", "H")


class Tool:
    """Exact life distribution of a tool of one type; cycle n = 1, 2, ... has wear n * inc."""

    def __init__(self, i, src, keep=1.0):                              # keep: probability that a potential shock occurs
        inc, thr = float(R.r0.INC_BY_TYPE[i]), float(R.r0.OSF_THR[i])
        tq, rpm, dT = src["tq"], src["rpm"], src["dT"]
        power = tq * rpm * 2 * np.pi / 60
        shock = ((dT < 8.6) & (rpm < 1380)) | (power < 3500) | (power > 9000)
        self.inc, self.n = inc, np.arange(1, int(np.ceil(240 / inc)) + 1)
        w = self.n * inc
        self.U = np.clip((240 - w) / 40, 0, 1)                         # P(wear limit above w)
        before = np.r_[1.0, self.U[:-1]]
        over = w[:, None] * tq[None, :] > thr
        self.o = over.mean(1)                                          # overstrain
        calm = np.where(shock, 1 - keep, 1 - 0.001 * keep)
        self.s = (~over * calm[None, :]).mean(1)                       # no failure in this cycle
        self.g = 1 - self.o - self.s                                   # other failure without overstrain
        L = np.r_[1.0, np.cumprod(self.s)[:-1]]
        self.S = np.r_[1.0, self.U * np.cumprod(self.s)]               # S[n]: alive after n cycles
        self.twf, self.osf, self.sh = (before - self.U) * L, self.U * L * self.o, self.U * L * self.g
        assert np.allclose(self.twf + self.osf + self.sh + self.S[1:], self.S[:-1]) and self.S[-1] == 0
        self.shock_rate = float(1 - calm.mean())

    def renewal(self, m, k):
        """Cost and cycles of one tool with replacement after m cycles; m beyond the last cycle means never."""
        m = min(m, len(self.n))
        a = self.S[m]
        return P * a + k * (1 - a), self.S[:m].sum()

    def mode_aware(self, m, k):
        m = min(m, len(self.n))
        c, d = self.renewal(m, k)
        late = self.sh[m:]
        return c + k * late.sum(), d + (late * np.arange(1, len(late) + 1)).sum()

    def stays(self, m, k):
        """One tool that is kept after other failures: cost and cycles until it is replaced or fails by wear."""
        here, c, d = 1.0, 0.0, 0.0
        for n in range(1, len(self.n) + 1):
            i, before = n - 1, 1.0 if n == 1 else self.U[n - 2]
            u = self.U[i] / before if before > 0 else 0.0              # no failure at the wear limit in this cycle
            d += here
            wear = 1 - u * (1 - self.o[i])
            shock = u * self.g[i]
            c += here * k * (wear + shock)
            fine = u * self.s[i]
            if n >= m:                                                 # a decision needs a cycle without a failure
                c += here * fine * P
                here *= shock
            else:
                here *= shock + fine
        assert here < 1e-12
        return c, d


def best(tools, w, k, kind):
    """Dinkelbach iteration over one replacement age per type."""
    tab = [np.array([getattr(t, kind)(m, k) for m in range(1, len(t.n) + 1)]) for t in tools]
    rho = 1.0
    while True:
        m = [int(np.argmin(a[:, 0] - rho * a[:, 1])) for a in tab]
        new = sum(q * a[i, 0] for q, a, i in zip(w, tab, m)) / sum(q * a[i, 1] for q, a, i in zip(w, tab, m))
        if new >= rho - 1e-15:
            return rho, [i + 1 for i in m]
        rho = new


def recursion(tools, w, k, rho, kind):
    """Backward recursion over the ages at a given cost rate: may any decision rule do better? Returns the best ages and the total, zero at the least cost."""
    total, ages = 0.0, []
    for q, t in zip(w, tools):
        ahead, act = None, []                                          # value after a cycle without failure, and after a shock that the tool survives
        after_shock = None
        for i in range(len(t.n) - 1, -1, -1):
            before = 1.0 if i == 0 else t.U[i - 1]
            u = t.U[i] / before if before > 0 else 0.0
            wear, shock, fine = 1 - u * (1 - t.o[i]), u * t.g[i], u * t.s[i]
            best_fine = P if ahead is None else min(P, ahead)          # decision after this cycle
            act.append(ahead is None or P <= ahead)
            stay = 0.0 if after_shock is None else after_shock
            value = -rho + wear * k + shock * (k + (stay if kind == "stays" else 0.0)) + fine * best_fine
            ahead = after_shock = value                                # value of running the cycle i + 1 with a tool of age i
        total += q * ahead
        act = act[::-1]
        first = act.index(True)
        assert all(act[first:]), "the best rule is not a replacement age"
        ages.append(first + 1)
    return ages, total


def rate(tools, w, ages, k, kind):
    x = [getattr(t, kind)(m, k) for t, m in zip(tools, ages)]
    return sum(q * c for q, (c, _) in zip(w, x)) / sum(q * d for q, (_, d) in zip(w, x))


def main():
    df, p, src = R.context()
    tools, w = [Tool(i, src) for i in range(3)], p["type_probs"]
    out = {"type_probs": w, "shock_rate": tools[0].shock_rate, "mean_life": [float(t.S.sum()) for t in tools],
           "share_wear": float(sum(q * (t.twf.sum() + t.osf.sum()) for q, t in zip(w, tools))),
           "share_osf_among_wear": float(sum(q * t.osf.sum() for q, t in zip(w, tools)) / sum(q * (t.twf.sum() + t.osf.sum()) for q, t in zip(w, tools)))}
    limits = list(range(100, 241, 5))
    for r in RATIOS:
        k, o = K[r], {}
        for kind in ("renewal", "mode_aware", "stays"):
            rho, ages = best(tools, w, k, kind)
            o[kind] = {"least_cost": rho, "ages": ages, "wear": [float(a * t.inc) for a, t in zip(ages, tools)]}
            if kind != "mode_aware":
                again, total = recursion(tools, w, k, rho, kind)
                assert abs(total) < 1e-9 and again == ages, (kind, r, again, ages, total)
                o[kind]["recursion"] = {"ages": again, "total": total}
        never = [len(t.n) for t in tools]
        for kind in ("renewal", "stays"):
            a = o["mode_aware"]["ages"]
            o[kind]["never"] = rate(tools, w, never, k, kind)
            o[kind]["cost_of_ages_chosen_by_mode_aware"] = rate(tools, w, a, k, kind)
            o[kind]["cost_of_ages_chosen_by_renewal"] = rate(tools, w, o["renewal"]["ages"], k, kind)
        o["by_wear_limit"] = {str(g): {kind: rate(tools, w, [int(np.ceil(g / t.inc)) for t in tools], k, kind) for kind in ("renewal", "mode_aware", "stays")} for g in limits}
        o["by_type_and_age"] = {t: {str(m): [q.renewal(m, k)[0] / q.renewal(m, k)[1], q.mode_aware(m, k)[0] / q.mode_aware(m, k)[1], q.stays(m, k)[0] / q.stays(m, k)[1]]
                                     for m in range(5, len(q.n) + 1)} for t, q in zip(TYPES, tools)}
        out[str(r)] = o
        print(r, {kind: (round(o[kind]["least_cost"], 5), o[kind]["ages"], o[kind]["wear"]) for kind in ("renewal", "mode_aware", "stays")})
        for kind in ("renewal", "stays"):
            x = o[kind]
            print("   ", kind, "never acts +%.2f%%" % (100 * (x["never"] / x["least_cost"] - 1)), "ages of the mode-aware rule +%.2f%%" % (100 * (x["cost_of_ages_chosen_by_mode_aware"] / x["least_cost"] - 1)),
                  "ages of the renewal rule +%.2f%%" % (100 * (x["cost_of_ages_chosen_by_renewal"] / x["least_cost"] - 1)))
        print("    mode-aware value of the renewal optimum %+.2f%%" % (100 * (rate(tools, w, o["renewal"]["ages"], k, "mode_aware") / o["renewal"]["least_cost"] - 1)))
    (RUN / "results/exact.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print({a: out[a] for a in ("type_probs", "shock_rate", "mean_life", "share_wear", "share_osf_among_wear")})
    rows = [x for x in json.loads((RUN / "results/renewal_rows.json").read_text(encoding="utf-8")) if x["s"] == 0]
    for ri, r in enumerate(RATIOS):
        o = out[str(r)]["renewal"]
        for a in ("ungated", "fine", "gate|0", "gate|1", "gate|2", "gate|3", "matched|1", "wear|1", "wear_limit", "wear_limit_by_type", "age_limit", "v1_ungated|-1"):
            v = np.array([x["rate"][a][ri] for x in rows])
            print(r, f"{a:20s} mean {v.mean():.5f}  above the least cost {100 * (v.mean() / o['least_cost'] - 1):+.2f}% (se {100 * v.std(ddof=1) / len(v) ** 0.5 / v.mean():.2f})")
        u = np.array([x["rate"]["wear_limit"][ri] for x in rows])
        e = np.array([out[str(r)]["by_wear_limit"].get(str(int(x["h"]["wear_limit"][ri])), {"renewal": o["never"]})["renewal"] for x in rows])
        print("   pooled estimate of the chosen wear limits against their exact cost %+.2f%% (se %.2f)" % (100 * (u.mean() / e.mean() - 1), 100 * (u - e).std(ddof=1) / len(u) ** 0.5 / e.mean()))


if __name__ == "__main__":
    main()
