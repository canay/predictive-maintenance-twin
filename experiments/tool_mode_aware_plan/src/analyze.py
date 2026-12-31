"""Analysis of the nested replicates: protocol items A1 (inside A2), A3, A4, A5, B2, B3, C1 to C3, G1 and H1.

Reads the stored first actions, terminal modes and episode lengths. All costs are computed here from four sums per policy and
pool: actions and total lead on episodes that end by TWF or OSF, and the same two sums on all other episodes.

    python analyze.py            the locked run (200, 30 and 30 replicates)
    python analyze.py FOLDER     any folder with the same layout (engineering units, used to test this script)
"""
import json
import sys
from pathlib import Path

import numpy as np

RUN = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
OUT = RUN / "results"
MAN = json.loads((RUN / "manifest.json").read_text(encoding="utf-8"))
ARMS, FAMILIES, CELLS, MODES, RATIOS = MAN["arms"], MAN["families"], MAN["cells"], MAN["modes"], [int(r) for r in MAN["ratios"]]
PLAN = {int(k): v for k, v in MAN["plan"].items()}
P = 1.0 + 0.05 * 2                                                    # preventive action and its downtime
K = {r: r + 0.05 * 10 for r in RATIOS}                                # corrective action and its downtime
SEED_FLIP, SEED_BOOT, N_FLIP, N_BOOT = 2612287001, 2612287002, 99999, 10000
KEYS = [(r, f) for r in RATIOS for f in range(4)]                     # the 12 family and ratio cells


class Scenario:
    def __init__(self, s):
        d, n = RUN / f"raw/scenario_{s}", PLAN[s]
        files = [d / f"rep_{r:03d}.npz" for r in range(n)]
        self.s, self.info = s, [json.loads(f.with_suffix(".json").read_text(encoding="utf-8")) for f in files]
        self.n = n
        rec, self.act, self.T, self.mode, self.act_val, self.T_val, self.mode_val, self.pass_ev = [], [], [], [], [], [], [], []
        for f in files:
            with np.load(f, allow_pickle=False) as z:
                rec.append(z["rec"])
                self.act.append(z["act_ev"].astype(np.int32))
                self.T.append(z["T_ev"].astype(np.int32))
                self.mode.append(z["mode_ev"].astype(np.int8))
                self.act_val.append(z["act_val"].astype(np.int32))
                self.T_val.append(z["T_val"].astype(np.int32))
                self.mode_val.append(z["mode_val"].astype(np.int8))
                self.pass_ev.append(z["pass_ev"])
        self.rec = np.stack(rec)                                      # replicate x record x column
        assert (self.rec[:, :, :4] == self.rec[0, :, :4]).all(), "record order differs between replicates"
        self.act, self.T, self.mode = np.stack(self.act), np.stack(self.T), np.stack(self.mode)
        self.index = {tuple(int(v) for v in k): i for i, k in enumerate(self.rec[0, :, :4])}
        self.aff, on = self.mode < 2, self.act >= 0
        lead = np.where(on, self.T[:, None, :] - 1 - self.act, 0)
        assert (lead[on] >= 1).all(), "an action at the terminal cycle"
        self.on, self.lead = on, lead
        self.E, self.L0 = self.T.shape[1], self.T.sum(1)

    def at(self, arm, ratio, fam=-1, cell=0):
        return self.index[(cell, ratio, ARMS.index(arm), fam)]

    def totals(self, i, cell=(1.0, 0.0, 0)):
        """Expected number of actions, failures and operating cycles of record i (one value per replicate)."""
        qt, qn, delta = cell
        on, lead = self.on[:, i], self.lead[:, i]
        prob = np.where(self.aff, np.where(lead >= delta, qt, 0.0), qn) * on
        return on.sum(1).astype(float), self.E - prob.sum(1), self.L0 - (prob * lead).sum(1)

    def rate(self, i, ratio, cell=(1.0, 0.0, 0)):
        a, f, t = self.totals(i, cell)
        return (a * P + f * K[ratio]) / t

    def mixed_rate(self, i, ratio, share):
        """Cost rate after reweighting the episodes to a given share of TWF and OSF endings."""
        on, lead, ea = self.on[:, i], self.lead[:, i], self.aff.sum(1)
        eu = self.E - ea
        na, nu = (on & self.aff).sum(1), (on & ~self.aff).sum(1)
        ca, ta = na * P + (ea - na) * K[ratio], (self.T * self.aff).sum(1) - (lead * self.aff).sum(1)
        cu, tu = nu * P + eu * K[ratio], (self.T * ~self.aff).sum(1)
        wa, wu = share * self.E / ea, (1 - share) * self.E / eu
        return (wa * ca + wu * cu) / (wa * ta + wu * tu)


def flip_p(d, *ns):
    """One-sided sign-flip test on the mean, alternative mean(d) > 0."""
    rng, n, obs, hits = np.random.default_rng([SEED_FLIP, *ns]), len(d), d.mean(), 0
    for lo in range(0, N_FLIP, 9999):
        m = min(9999, N_FLIP - lo)
        hits += int(((rng.integers(0, 2, (m, n)) * 2 - 1) @ d / n >= obs - 1e-15 * max(1.0, abs(obs))).sum())
    return (hits + 1) / (N_FLIP + 1)


_boot = {}


def boot_index(n):
    if n not in _boot:
        _boot[n] = np.random.default_rng([SEED_BOOT, n]).integers(0, n, (N_BOOT, n))
    return _boot[n]


def summary(ctrl, gate):
    """Control minus gate: positive values favour the gate."""
    d, ix = ctrl - gate, boot_index(len(ctrl))
    bd, bc = d[ix].mean(1), ctrl[ix].mean(1)
    sd = d.std(ddof=1) if len(d) > 1 else np.nan
    bz = bd / np.maximum(d[ix].std(1, ddof=1), 1e-300)
    q = lambda v: [float(x) for x in np.quantile(v, [0.025, 0.975])]  # noqa: E731
    return {"mean": float(d.mean()), "ci": q(bd), "percent": float(100 * d.mean() / ctrl.mean()), "percent_ci": q(100 * bd / bc),
            "dz": float(d.mean() / sd) if sd > 0 else 0.0, "dz_ci": q(bz), "sd_percent": float(100 * sd / ctrl.mean()),
            "replicates_gate_cheaper": int((d > 0).sum()), "equal": int((d == 0).sum())}


def holm(p):
    order, out, run = np.argsort(p, kind="stable"), np.empty(len(p)), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - k) * p[i]))
        out[i] = run
    return out


def controls(sc, cell=0):
    return {"matched": lambda r, f: sc.at("matched", r, f, cell), "raw_wear": lambda r, f: sc.at("wear", r, f, cell), "permuted": lambda r, f: sc.at("permuted", r, f, cell),
            "ungated": lambda r, f: sc.at("ungated", r, -1, cell), "fine": lambda r, f: sc.at("fine", r, -1, cell)}


def contrasts(sc, sel_cell=0, score_cell=(1.0, 0.0, 0), share=None):
    fn = (lambda i, r: sc.rate(i, r, score_cell)) if share is None else (lambda i, r: sc.mixed_rate(i, r, share))
    out = {}
    for r, f in KEYS:
        g = fn(sc.at("gate", r, f, sel_cell), r)
        out[f"{r}|{FAMILIES[f]}"] = {name: summary(fn(ix(r, f), r), g) for name, ix in controls(sc, sel_cell).items()}
    return out


def primary(sc):
    rows, p = {}, []
    for c, (r, f) in enumerate(KEYS):
        g = sc.rate(sc.at("gate", r, f), r)
        row = {}
        for k, name in enumerate(("matched", "raw_wear")):
            x = sc.rate(controls(sc)[name](r, f), r)
            row[name] = {**summary(x, g), "p": flip_p(x - g, c, k)}
        row["gate_rate"], row["p_cell"] = float(g.mean()), max(row["matched"]["p"], row["raw_wear"]["p"])
        rows[f"{r}|{FAMILIES[f]}"] = row
        p.append(row["p_cell"])
    for row, h in zip(rows.values(), holm(np.array(p))):
        row["p_holm"], row["pass"] = float(h), bool(h <= 0.05)
    return {"cells": rows, "passes": sum(v["pass"] for v in rows.values())}


def describe(sc):
    """Settings, actions, outcomes and burden of every arm (cell 0)."""
    out = {}
    for r in RATIOS:
        for arm in ARMS:
            for f in ([-1] if arm.startswith(("ungated", "fine")) else range(4)):
                i = sc.at(arm, r, f)
                a, fl, t = sc.totals(i)
                on, lead, h = sc.on[:, i], sc.lead[:, i], sc.rec[:, i, 5]
                late = (on & ~sc.aff) | (on & (lead > 30))
                row = {"rate": float(sc.rate(i, r).mean()), "actions": float(a.mean()), "actions_sd": float(a.std(ddof=1)), "failures": float(fl.mean()), "cycles": float(t.mean()),
                       "availability": float((t / (t + 2 * a + 10 * fl)).mean()), "b15": float((np.maximum(lead - 15, 0).sum(1) / t).mean()), "fa30": float(np.mean(late.sum(1) / np.maximum(a, 1))),
                       "failures_per_1000": float((1000 * fl / t).mean()), "h_median": float(np.median(h)), "h_min": int(h.min()), "h_max": int(h.max()),
                       "h_counts": {str(int(v)): int(n) for v, n in zip(*np.unique(h, return_counts=True))},
                       "actions_by_mode": {m: float((on & (sc.mode == k)).sum(1).mean()) for k, m in enumerate(MODES)}, "never_acts": int((h < 0).sum())}
                if arm.startswith(("gate", "permuted")):
                    cfg, n = np.unique(sc.rec[:, i, 4], return_counts=True)
                    top = np.argsort(-n)[:3]
                    row["configs"] = {MAN["config_ids"][int(cfg[k])]: int(n[k]) for k in top}
                    row["distinct_configs"] = int(len(cfg))
                out[f"{r}|{arm}|{FAMILIES[f] if f >= 0 else '-'}"] = row
    return out


def quality(sc):
    """Reported properties of the controls and of the search grids."""
    out = {"matched": {}, "permuted_differs_from_gate": {}, "ratio10_and_20_same_setting": {}}
    for r, f in KEYS:
        g, m, fine = sc.at("gate", r, f), sc.at("matched", r, f), sc.at("fine", r)
        gv = np.array([(a[m] >= 0).sum() - (a[g] >= 0).sum() for a in sc.act_val])
        ge = sc.on[:, m].sum(1) - sc.on[:, g].sum(1)
        x, y = sc.rate(m, r), sc.rate(fine, r)
        out["matched"][f"{r}|{FAMILIES[f]}"] = {"validation_gap_mean": float(gv.mean()), "validation_gap_abs_mean": float(np.abs(gv).mean()), "validation_gap_abs_max": int(np.abs(gv).max()),
                                                "evaluation_gap_mean": float(ge.mean()), "evaluation_gap_abs_mean": float(np.abs(ge).mean()), "penalty_against_fine_percent": float(100 * (x - y).mean() / y.mean())}
        out["permuted_differs_from_gate"][f"{r}|{FAMILIES[f]}"] = float((sc.act[:, sc.at("permuted", r, f)] != sc.act[:, g]).mean())
    for f in range(4):
        a, b = sc.rec[:, sc.at("gate", 10, f), 4:6], sc.rec[:, sc.at("gate", 20, f), 4:6]
        out["ratio10_and_20_same_setting"][FAMILIES[f]] = int((a == b).all(1).sum())
    ds = [i["distinct"] for i in sc.info]
    out["distinct_policies"] = {k: {"mean": np.mean([d[k] for d in ds], axis=0).round(1).tolist() if isinstance(ds[0][k], list) else float(np.mean([d[k] for d in ds])),
                                    "min": np.min([d[k] for d in ds], axis=0).tolist(), "max": np.max([d[k] for d in ds], axis=0).tolist()} for k in ds[0]}
    return out


def propagation(sc):
    """The r0 selector inside the replicates: original against corrected accounting, both scored with the corrected rule."""
    out = {}
    for r in RATIOS:
        uo, uc = sc.at("ungated_origsel", r), sc.at("ungated_corrsel", r)
        out[f"{r}|ungated"] = {"setting_changed": int((sc.rec[:, uo, 5] != sc.rec[:, uc, 5]).sum()), "cost_of_original_selection": summary(sc.rate(uo, r), sc.rate(uc, r)),
                               "actions_original": float(sc.on[:, uo].sum(1).mean()), "actions_corrected": float(sc.on[:, uc].sum(1).mean()),
                               "h_original": float(sc.rec[:, uo, 5].mean()), "h_corrected": float(sc.rec[:, uc, 5].mean())}
        for f in range(4):
            go, gc = sc.at("gate_origsel", r, f), sc.at("gate_corrsel", r, f)
            out[f"{r}|{FAMILIES[f]}"] = {"setting_changed": int((sc.rec[:, go, 4:6] != sc.rec[:, gc, 4:6]).any(1).sum()), "cost_of_original_selection": summary(sc.rate(go, r), sc.rate(gc, r)),
                                         "actions_original": float(sc.on[:, go].sum(1).mean()), "actions_corrected": float(sc.on[:, gc].sum(1).mean()),
                                         "h_original": float(sc.rec[:, go, 5].mean()), "h_corrected": float(sc.rec[:, gc, 5].mean()),
                                         "gate_against_ungated_original": summary(sc.rate(uo, r), sc.rate(go, r)), "gate_against_ungated_corrected": summary(sc.rate(uc, r), sc.rate(gc, r))}
    return out


def burden(sc):
    """C1 to C3: number of the 12 cells in which the gate has the larger mean burden, for every variant."""
    def value(i, x, den, only):
        on, lead = sc.on[:, i], sc.lead[:, i]
        use = on & sc.aff if only else on
        num = (np.maximum(lead - x, 0) * use).sum(1).astype(float)
        base = {"own_cycles": sc.totals(i)[2], "common_cycles": sc.L0.astype(float), "per_action": np.maximum(use.sum(1), 1).astype(float)}[den]
        return (num / base).mean()

    def false(i, y):
        on, lead = sc.on[:, i], sc.lead[:, i]
        bad = (on & ~sc.aff) | (on & sc.aff & (lead > y))
        return float(np.mean(bad.sum(1) / np.maximum(on.sum(1), 1)))
    out = {}
    for name in ("matched", "raw_wear"):
        ix = controls(sc)[name]
        for only in (False, True):
            for den in ("own_cycles", "common_cycles", "per_action"):
                for x in (5, 10, 15, 20, 30):
                    out[f"{name}|B{x}|{den}|{'affectable' if only else 'all'}"] = int(sum(value(sc.at("gate", r, f), x, den, only) > value(ix(r, f), x, den, only) + 1e-12 for r, f in KEYS))
        for y in (10, 20, 30, 40):
            out[f"{name}|FA{y}"] = int(sum(false(sc.at("gate", r, f), y) > false(ix(r, f), y) + 1e-12 for r, f in KEYS))
        out[f"{name}|unaffected_actions"] = int(sum((sc.on[:, sc.at("gate", r, f)] & ~sc.aff).sum(1).mean() > (sc.on[:, ix(r, f)] & ~sc.aff).sum(1).mean() + 1e-12 for r, f in KEYS))
    return out


def composition(sc):
    """B2, composition only: fixed policies, reweighted endings. Also the share at which the mean difference changes sign."""
    grid, out = np.linspace(0.02, 0.98, 97), {"observed_share": float(sc.aff.mean())}
    for share in (0.35, 0.386, 0.50):
        out[f"{share}"] = contrasts(sc, share=share)
    zero = {}
    for r, f in KEYS:
        for name, ix in controls(sc).items():
            g, c = sc.at("gate", r, f), ix(r, f)
            d = np.array([(sc.mixed_rate(c, r, s) - sc.mixed_rate(g, r, s)).mean() for s in grid])
            cross = [float(grid[k] + (grid[k + 1] - grid[k]) * d[k] / (d[k] - d[k + 1])) for k in range(len(grid) - 1) if d[k] * d[k + 1] < 0]
            zero[f"{r}|{FAMILIES[f]}|{name}"] = {"sign_changes_at": cross, "gate_cheaper_below": bool(d[0] > 0)}
    out["break_even"] = zero
    return out


def prevention(sc):
    out = {}
    for c, cell in enumerate(CELLS):
        for kind, sel in (("frozen", 0), ("reselected", c)):
            v = contrasts(sc, sel_cell=sel, score_cell=tuple(cell))
            both = [k for k, x in v.items() if x["matched"]["mean"] > 0 and x["raw_wear"]["mean"] > 0]
            out[f"{cell[0]}|{cell[1]}|{int(cell[2])}|{kind}"] = {"contrasts": v, "gate_cheaper_than_both": len(both),
                "intervals_above_zero_for_both": sum(x["matched"]["ci"][0] > 0 and x["raw_wear"]["ci"][0] > 0 for x in v.values()), "cells": both,
                "gate_cheaper_than_ungated": sum(x["ungated"]["mean"] > 0 for x in v.values())}
    return out


def diagnostics(sc):
    """Actions, failures, cost and credited preventions per terminal mode (cell 0), summed over the replicates."""
    out = {}
    for r in RATIOS:
        for arm in ("ungated", "fine", "gate", "matched", "wear", "permuted"):
            for f in ([-1] if arm in ("ungated", "fine") else range(4)):
                on, row = sc.on[:, sc.at(arm, r, f)], {}
                for k, m in enumerate(MODES):
                    e, a = int((sc.mode == k).sum()), int((on & (sc.mode == k)).sum())
                    prevented = a if k < 2 else 0
                    row[m] = {"episodes": e, "actions": a, "credited_preventions": prevented, "failures": e - prevented, "cost": round(a * P + (e - prevented) * K[r], 6)}
                total = sc.rate(sc.at(arm, r, f), r) * sc.totals(sc.at(arm, r, f))[2]
                assert abs(sum(v["cost"] for v in row.values()) - total.sum()) < 1e-6 * total.sum(), "mode costs do not add up"
                out[f"{r}|{arm}|{FAMILIES[f] if f >= 0 else '-'}"] = row
    assert all(v[m]["credited_preventions"] == 0 for v in out.values() for m in ("HDF", "PWF", "RNF"))
    return out


def practical(sc):
    """H1: size of the differences per 1,000 operating cycles in units of one corrective action, and failures avoided."""
    out = {}
    for r, f in KEYS:
        g, row = sc.at("gate", r, f), {}
        ga, gf, gt = sc.totals(g)
        for name, ix in controls(sc).items():
            a, fl, t = sc.totals(ix(r, f))
            row[name] = {"cost_in_corrective_actions": float(1000 * (sc.rate(ix(r, f), r) - sc.rate(g, r)).mean() / K[r]),
                         "failures_avoided_by_gate": float(1000 * (fl / t - gf / gt).mean()), "actions_saved_by_gate": float(1000 * (a / t - ga / gt).mean())}
        out[f"{r}|{FAMILIES[f]}"] = row
    return out


def population(sc):
    g = lambda k: np.array([i[k] for i in sc.info], float)            # noqa: E731
    return {"replicates": sc.n, "share": float(sc.aff.mean()), "mode_share": {m: float((sc.mode == k).mean()) for k, m in enumerate(MODES)}, "mean_life": float(sc.T.mean()),
            "wear_mean": float(g("wear_mean_ev").mean()), "wear_ks": float(g("wear_ks_ai4i").mean()), "rul_rmse": [float(g("rul_rmse").mean()), float(g("rul_rmse").std(ddof=1))],
            "rul_mae": [float(g("rul_mae").mean()), float(g("rul_mae").std(ddof=1))], "pass_rate": {FAMILIES[f]: float(np.mean([p[np.array(MAN["config_family"]) == f].mean() for p in sc.pass_ev])) for f in range(4)}}


def save(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("yazildi:", name, flush=True)


if __name__ == "__main__":
    s0 = Scenario(0)
    save("primary.json", primary(s0))
    save("secondary.json", contrasts(s0))
    save("arms.json", describe(s0))
    save("quality.json", quality(s0))
    save("propagation.json", propagation(s0))
    save("burden.json", burden(s0))
    save("composition.json", composition(s0))
    save("prevention.json", prevention(s0))
    save("r1_mode_diagnostics.json", diagnostics(s0))
    save("practical.json", practical(s0))
    pop = {"0": population(s0)}
    del s0
    for s in (1, 2):
        if all((RUN / f"raw/scenario_{s}/rep_{r:03d}.json").is_file() for r in range(PLAN[s])):
            sc = Scenario(s)
            save(f"scenario_{s}.json", {"contrasts": contrasts(sc), "arms": describe(sc)})
            pop[str(s)] = population(sc)
        else:
            print("eksik senaryo:", s)
    save("populations.json", pop)
