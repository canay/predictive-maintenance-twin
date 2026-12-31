"""Data figures of the revised article. Reads result files only; prints every resolved path.

    python code/figures_base.py OUT_DIR [--nested DIR] [--faults DIR] [--side DIR] [--only NAME ...]
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
from matplotlib.font_manager import FontProperties  # noqa: E402


def data_roles(size):
    return {k: FontProperties(family="DejaVu Sans", size=size) for k in ("D1", "D2")}


try:
    from figure_axis_guard import assert_within_axes, declare_clip, panel_gap_advisories
except ImportError:                                                    # copy without the local helper
    def assert_within_axes(fig):
        return None

    def declare_clip(ax, axis, reason):
        return None

    def panel_gap_advisories(fig, printed_width_mm=None):
        return []

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--nested", default=str(ROOT / "experiments/tool_mode_aware_plan/results"))
ap.add_argument("--faults", default=str(ROOT / "experiments/seeded_faults_1/results"))
ap.add_argument("--side", default=str(ROOT / "experiments/tool_side_analyses/results"))
ap.add_argument("--extra", default=str(ROOT / "experiments/tool_rule_audit/results"))
ap.add_argument("--faults2", default=str(ROOT / "experiments/seeded_faults_2/results"))
ap.add_argument("--only", nargs="*")
A = ap.parse_args()
OUT = Path(A.out)
OUT.mkdir(parents=True, exist_ok=True)
F = data_roles(8.0)
AX, NOTE = F["D1"], F["D2"]
BLUE, TEAL, VIOLET, GRAY, INK = "#2166ac", "#00a888", "#7a5fd0", "#8a8f98", "#1f2933"
W = 7.09                                                              # full text width of the journal class, inches
FAM = ["abs_existing", "signed_top", "signed_share", "counterfactual_reset"]
FAM_NAME = {"abs_existing": "Absolute top-2", "signed_top": "Signed top-k", "signed_share": "Signed share", "counterfactual_reset": "Wear reset"}
RATIOS = [5, 10, 20]
plt.rcParams.update({"axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "axes.edgecolor": INK, "axes.unicode_minus": True, "pdf.fonttype": 42, "mathtext.fontset": "custom", "mathtext.rm": F["D1"].get_name(),
                     "mathtext.it": F["D1"].get_name(), "mathtext.default": "regular"})
SOURCES = []


def read(folder, name):
    p = Path(folder) / name
    SOURCES.append(str(p))
    return json.loads(p.read_text(encoding="utf-8"))


def dress(ax, xlabel=None, ylabel=None, letter=None, drop=-0.30):
    for t in ax.get_xticklabels() + ax.get_yticklabels():
        t.set_fontproperties(AX)
        t.set_fontsize(7.5)
        t.set_color(INK)
    if xlabel:
        ax.set_xlabel(xlabel, fontproperties=AX, fontsize=8, color=INK)
    if ylabel:
        ax.set_ylabel(ylabel, fontproperties=AX, fontsize=8, color=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if letter:
        ax.text(0.5, drop, f"({letter})", transform=ax.transAxes, ha="center", va="top", fontproperties=NOTE, fontsize=9, color=INK)


def note(ax, x, y, s, **k):
    return ax.text(x, y, s, fontproperties=NOTE, fontsize=k.pop("fontsize", 8), color=k.pop("color", INK), **k)


def spaced(fig, widths, gaps, **kw):
    """Panels in one row with their own room between them; widths and gaps share one unit."""
    cols = [widths[0]]
    for g, w in zip(gaps, widths[1:]):
        cols += [g, w]
    gs = fig.add_gridspec(1, len(cols), width_ratios=cols, wspace=0, **kw)
    return [fig.add_subplot(gs[0, 2 * i]) for i in range(len(widths))]


def save(fig, name, printed_width_mm=180):
    assert_within_axes(fig)                                            # no plotted value may lie outside its axes unless the clip is declared
    for line in panel_gap_advisories(fig, printed_width_mm=printed_width_mm):
        print(line)
    for ext, dpi in (("png", 600), ("pdf", 600)):
        fig.savefig(OUT / f"{name}.{ext}", dpi=dpi, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("yazildi:", OUT / f"{name}.png")


def rows_layout():
    """Twelve rows in three groups, from top to bottom."""
    y, pos = 0.0, {}
    for r in RATIOS:
        for f in FAM:
            pos[(r, f)] = y
            y -= 1.0
        y -= 0.7
    return pos


def forest(ax, data, controls, pos, limits):
    n = len(controls)
    for k, (name, label, color, marker) in enumerate(controls):
        off = (0.5 * (n - 1) - k) * 0.30
        for (r, f), y in pos.items():
            v = data[f"{r}|{f}"][name]
            ax.plot(v["percent_ci"], [y + off] * 2, color=color, lw=1.3, solid_capstyle="round", zorder=2)
            ax.plot(v["percent"], y + off, marker=marker, ms=4.6, mfc=color, mec="white", mew=0.5, ls="none", zorder=3)
    ax.axvline(0, color=INK, lw=0.8, zorder=1)
    ax.set_xlim(*limits)
    ax.set_ylim(min(pos.values()) - 0.7, 0.9)
    ax.grid(axis="x", color="#d9dce1", lw=0.5)
    ax.set_axisbelow(True)


def fig_primary():
    prim, sec, pos = read(A.nested, "primary.json")["cells"], read(A.nested, "secondary.json"), rows_layout()
    lo = min(v["percent_ci"][0] for c in sec.values() for v in c.values())
    hi = max(v["percent_ci"][1] for c in sec.values() for v in c.values())
    pad = 0.06 * (hi - lo)
    limits = (min(lo - pad, -0.5), max(hi + pad, 0.5))
    fig, axes = plt.subplots(1, 2, figsize=(W, 4.15), sharey=True, gridspec_kw={"wspace": 0.08})
    left = [("matched", "Matched threshold", BLUE, "o"), ("raw_wear", "Wear gate", TEAL, "s")]
    right = [("permuted", "Shuffled gate", VIOLET, "D"), ("ungated", "Ungated policy", GRAY, "^")]
    forest(axes[0], prim, left, pos, limits)
    forest(axes[1], sec, right, pos, limits)
    axes[0].set_yticks(list(pos.values()))
    axes[0].set_yticklabels([FAM_NAME[f] for _, f in pos])
    for ax, controls, letter in ((axes[0], left, "a"), (axes[1], right, "b")):
        dress(ax, "Control cost minus gate cost (% of control cost)", None, letter, -0.155)
        ax.legend(handles=[Line2D([], [], color=c, marker=m, ms=4.6, mec="white", mew=0.5, lw=1.3, label=lab) for _, lab, c, m in controls], prop=NOTE, frameon=False,
                  loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=1.6, columnspacing=1.4)
    axes[1].tick_params(axis="y", length=0)
    for r in RATIOS:
        y = np.mean([pos[(r, f)] for f in FAM])
        note(axes[1], 1.02, y, f"Cost ratio {r}", transform=axes[1].get_yaxis_transform(), rotation=270, ha="left", va="center")
    save(fig, "fig_primary")


def fig_mix():
    comp, pop, prev = read(A.nested, "composition.json"), read(A.nested, "populations.json"), read(A.nested, "prevention.json")
    sec = read(A.nested, "secondary.json")
    scen = {s: read(A.nested, f"scenario_{s}.json")["contrasts"] for s in ("1", "2") if (Path(A.nested) / f"scenario_{s}.json").is_file()}
    shares = [comp["observed_share"], 0.35, 0.386, 0.50]
    fig = plt.figure(figsize=(W, 2.95))
    outer = fig.add_gridspec(1, 2, width_ratios=[2.1, 1.0], wspace=0.34)
    inner = outer[0].subgridspec(1, 2, wspace=0.42)
    axes = [fig.add_subplot(inner[0]), fig.add_subplot(inner[1]), fig.add_subplot(outer[1])]
    styles = {"signed_top": (BLUE, "o"), "abs_existing": (TEAL, "s"), "counterfactual_reset": (VIOLET, "D"), "signed_share": (GRAY, "^")}
    for ax, ctrl, letter, title in ((axes[0], "matched", "a", "Matched threshold"), (axes[1], "ungated", "b", "Ungated policy")):
        for f in FAM:
            color, marker = styles[f]
            y = [sec[f"10|{f}"][ctrl]["percent"]] + [comp[k][f"10|{f}"][ctrl]["percent"] for k in ("0.35", "0.386", "0.5")]
            ax.plot([100 * s for s in shares], y, color=color, lw=1.5, marker=marker, ms=4.2, mec="white", mew=0.5, zorder=3)
            for s, d in scen.items():
                v, x = d[f"10|{f}"][ctrl], 100 * pop[s]["share"] + {"abs_existing": -1.2, "signed_top": -0.4, "signed_share": 0.4, "counterfactual_reset": 1.2}[f]
                ax.plot([x, x], v["percent_ci"], color=color, lw=0.9, zorder=2)
                ax.plot(x, v["percent"], marker=marker, ms=4.4, mfc="white", mec=color, mew=1.0, ls="none", zorder=4)
        ax.axhline(0, color=INK, lw=0.8)
        ax.grid(axis="y", color="#d9dce1", lw=0.5)
        ax.set_axisbelow(True)
        ax.set_xlim(15, 56)
        ax.set_xticks([20, 30, 40, 50])
        dress(ax, "TWF and OSF endings (%)", f"{title} minus gate (%)", letter, -0.25)
    ax = axes[2]                                                      # range of the 12 mean differences for every prevention assumption
    rows = [(q, n, 0) for q in (1.0, 0.75, 0.5) for n in (0.0, 0.1, 0.25)] + [(1.0, 0.0, 2), (1.0, 0.0, 5)]
    y, names, at = 0.0, [], []
    for i, (q, n, lead) in enumerate(rows):
        if i in (3, 6, 9):
            y -= 0.55
        cells = prev[f"{q}|{n}|{lead}|reselected"]["contrasts"].values()
        for ctrl, color, off in (("matched", INK, 0.17), ("raw_wear", "#9aa1ab", -0.17)):
            v = [c[ctrl]["percent"] for c in cells]
            ax.plot([min(v), max(v)], [y + off] * 2, color=color, lw=2.6, solid_capstyle="butt", zorder=3)
        names.append(f"{q:.2f} / {n:.2f}" if not lead else f"Lead \u2265 {lead}")
        at.append(y)
        y -= 1.0
    ax.axvline(0, color=INK, lw=0.8, zorder=1)
    ax.set_yticks(at, names)
    ax.set_ylim(at[-1] - 0.7, 0.7)
    ax.grid(axis="x", color="#d9dce1", lw=0.5)
    ax.set_axisbelow(True)
    ax.set_xticks([-6, -4, -2, 0])
    dress(ax, "Control minus gate (%)", "Prevention of TWF, OSF / other modes", "c", -0.25)
    for lab in ax.get_yticklabels():
        lab.set_fontsize(7)
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=[Line2D([], [], color=INK, lw=2.6, label="Matched"), Line2D([], [], color="#9aa1ab", lw=2.6, label="Wear gate")], prop=NOTE, frameon=False,
              loc="lower center", bbox_to_anchor=(0.40, 0.99), ncol=2, handlelength=1.2, columnspacing=1.0, handletextpad=0.5)
    handles = [Line2D([], [], color=styles[f][0], marker=styles[f][1], ms=4.2, mec="white", mew=0.5, lw=1.5, label=FAM_NAME[f]) for f in FAM]
    fig.legend(handles=handles, prop=NOTE, frameon=False, loc="lower center", bbox_to_anchor=(0.36, 0.872), ncol=4, handlelength=1.4, columnspacing=1.0, handletextpad=0.5)
    save(fig, "fig_mix")


def fig_reversal():
    p_over_k, x = {5: 1.1 / 5.5, 10: 1.1 / 10.5, 20: 1.1 / 20.5}, np.linspace(0, 0.999, 1500)
    fig, ax = plt.subplots(figsize=(4.7, 3.0))
    for r, color, shade in ((5, BLUE, 0.10), (10, TEAL, 0.14), (20, VIOLET, 0.20)):
        q = p_over_k[r]
        y, on = np.minimum(q / (1 - x), 1.0), x < 1 - q
        ax.fill_between(x[on], 0, y[on], color=color, alpha=shade, lw=0, zorder=1)
        ax.plot(x[on], y[on], color=color, lw=1.6, zorder=3)
    for r, dx in ((5, 0.0), (10, -0.012), (20, 0.018)):
        note(ax, 1 - p_over_k[r] + dx, 1.02, str(r), ha="center", va="bottom")
    note(ax, 0.755, 1.02, "Cost ratio", ha="right", va="bottom")
    pop = read(A.nested, "populations.json")["0"]["share"]
    for v, s in ((pop, "Simulated mix"), (0.386, "AI4I labels")):
        ax.axhline(v, color=INK, lw=0.8, ls=(0, (4, 3)), zorder=2)
        note(ax, 1.015, v, s, ha="left", va="center")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    dress(ax, "Lead of the action divided by mean life", "Share of TWF and OSF endings")
    save(fig, "fig_reversal")


def fig_faults():
    d = read(A.faults, "summary.json")
    stages = [("account", "Accounting"), ("accept", "Thresholds"), ("infer", "Inference")]   # controls: one relevant fault in all systems, reported in the text
    names = {"S1": "Tool replacement", "S2": "k-out-of-n repair", "S3": "Age replacement", "S4": "Gamma deterioration", "S5": "Two-unit system"}
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.35), sharey=True, gridspec_kw={"wspace": 0.10})
    order = ["S1", "S2", "S3", "S4", "S5"]
    ypos = {"S1": 0, "S2": -1, "S3": -2.5, "S4": -3.5, "S5": -4.5}
    for ax, (g, title), letter in zip(axes, stages, "abc"):
        ax.axvline(80, color=INK, lw=0.7, ls=(0, (4, 3)), zorder=1)
        for s in order:
            row = next((r for r in d["table"] if r["system"] == s and r["stage"] == g), None)
            if row is None:
                note(ax, 50, ypos[s], "not applicable", ha="center", va="center", color=GRAY)
                continue
            if row["relevant"] == 0:
                note(ax, 50, ypos[s], "no relevant fault", ha="center", va="center", color=GRAY)
                continue
            a, b = 100 * row["p1"] / row["relevant"], 100 * row["p2"] / row["relevant"]
            ax.plot([a, b], [ypos[s]] * 2, color="#c5cad3", lw=1.6, zorder=2)
            ax.plot(a, ypos[s], marker="o", ms=5.6, mfc="white", mec=GRAY, mew=1.3, ls="none", zorder=3)
            ax.plot(b, ypos[s], marker="o", ms=5.6, mfc=BLUE, mec="white", mew=0.5, ls="none", zorder=4)
            note(ax, 110, ypos[s], f"{row['relevant']}", ha="center", va="center", fontsize=7.5, color="#5a626e")
        ax.set_xlim(-4, 116)
        note(ax, 110, 0.62, "Faults", ha="center", va="bottom", fontsize=7, color="#5a626e")
        ax.set_ylim(-5.1, 0.7)
        ax.set_xticks([0, 50, 100])
        ax.grid(axis="x", color="#e3e6ea", lw=0.5)
        ax.set_axisbelow(True)
        dress(ax, "Faults found (%)", None, letter, -0.27)
        note(ax, 0.42, 1.02, title, transform=ax.transAxes, ha="center", va="bottom", fontsize=8.5)
        if letter != "a":
            ax.tick_params(axis="y", length=0)
    axes[0].set_yticks([ypos[s] for s in order])
    axes[0].set_yticklabels([names[s] for s in order])
    fig.legend(handles=[Line2D([], [], marker="o", ms=5.6, mfc=BLUE, mec="white", ls="none", label="Four checks"), Line2D([], [], marker="o", ms=5.6, mfc="white", mec=GRAY, mew=1.3, ls="none", label="Established tests")],
               prop=NOTE, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.965), ncol=2, handletextpad=0.3, columnspacing=1.6)
    save(fig, "fig_faults")


def fig_frontier():
    """Supplement: all thresholds and configurations in the shared evaluation pools; saturated thresholds are drawn once, as rings."""
    import csv
    base = ROOT / "experiments"
    p1 = base / "tool_shared_pools_frontier/processed/corrected_frontier_points.csv"
    p2 = base / "tool_shared_pools_rescored/processed/mechanism_corrected_evaluation_rows.csv"
    SOURCES.extend([str(p1), str(p2)])
    pts, sel = list(csv.DictReader(open(p1, encoding="utf-8"))), list(csv.DictReader(open(p2, encoding="utf-8")))
    fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.7), gridspec_kw={"wspace": 0.38})
    for ax, r, letter in zip(axes, RATIOS, "abc"):
        cur = [q for q in pts if int(float(q["ratio"])) == r]
        xy = lambda q: (float(q["excess15_per_op"]), float(q["cost_rate"]))   # noqa: E731
        gate = [q for q in cur if q["kind"] == "gate"]
        below, sat = {xy(q) for q in gate if int(float(q["h"])) < 40}, {}
        for q in gate:
            if int(float(q["h"])) >= 40:
                sat.setdefault(q["config_id"], set()).add(xy(q))
        assert all(len({(round(a, 12), round(b, 12)) for a, b in v}) == 1 for v in sat.values()), "thresholds of 40 and more differ"
        ax.scatter(*zip(*below), s=5, color="#aab2bd", lw=0, alpha=0.7, zorder=1)
        ax.scatter(*zip(*[next(iter(v)) for v in sat.values()]), s=20, facecolors="none", edgecolors=VIOLET, lw=0.8, zorder=3)
        line = sorted(xy(q) for q in cur if q["kind"] == "scalar" and q["is_scalar_pareto"] == "1")
        ax.plot(*zip(*line), color=INK, lw=1.0, marker="o", ms=2.6, mfc="white", mew=0.6, zorder=4)
        for f_ in FAM:
            rows = [q for q in sel if int(q["ratio"]) == r and q["family"] == f_]
            ax.plot(np.mean([float(q["gate_excess15_per_op"]) for q in rows]), np.mean([float(q["gate_cost_rate"]) for q in rows]), marker="s", ms=4.6, color=BLUE, mec="white", mew=0.5, ls="none", zorder=5)
        ax.set_xscale("symlog", linthresh=5e-5, linscale=1.0)
        ax.set_xlim(-2e-6, 0.2)
        assert max(xy(q)[0] for q in gate) < 0.2 and max(a for a, _ in line) < 0.2, "point outside the axis"
        ax.set_xticks([0, 1e-4, 1e-3, 1e-2, 1e-1], ["0", "", "0.001", "", "0.1"])
        ax.minorticks_off()
        ax.grid(color="#e3e6ea", lw=0.5)
        ax.set_axisbelow(True)
        dress(ax, "Early-action burden per cycle" if r == 10 else None, "Cost per cycle" if r == 5 else None, letter, -0.27)
        for t in ax.get_xticklabels() + ax.get_yticklabels():
            t.set_fontsize(6.8)
        note(ax, 0.5, 0.97, f"Cost ratio {r}", transform=ax.transAxes, ha="center", va="top")
    fig.legend(handles=[Line2D([], [], color=INK, lw=1.0, marker="o", ms=2.6, mfc="white", mew=0.6, label="Best threshold policies"), Line2D([], [], marker="o", ms=3, color="#aab2bd", ls="none", label="Gates, h below 40"),
                        Line2D([], [], marker="o", ms=4.6, mfc="none", mec=VIOLET, mew=0.8, ls="none", label="Gates, h of 40 to 60"), Line2D([], [], marker="s", ms=4.6, color=BLUE, mec="white", ls="none", label="Selected gate families")],
               prop=NOTE, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.95), ncol=4, handletextpad=0.4, columnspacing=1.2)
    save(fig, "fig_frontier")


def fig_saving():
    """Cost saved against the ungated policy: gates, rules without an explanation, and a gate that knows the failure mode."""
    rows = [x for x in read(A.extra, "stored_rows.json") if x["s"] == 0]
    loop = read(A.extra, "closed_loop.json")["new_tool"]["contrasts"] if (Path(A.extra) / "closed_loop.json").is_file() else None
    boot = np.random.default_rng(271001).integers(0, len(rows), (10000, len(rows)))
    base = np.array([x["rate"]["ungated|-1"] for x in rows])
    items = [(FAM_NAME[f] + " gate", lambda x, i=i: x["rate"][f"gate|{i}"], "gate", i) for i, f in enumerate(FAM)]
    items += [("Fine threshold", lambda x: x["rate"]["fine|-1"], "rule", "fine"), ("Wear gate (60 candidates)", lambda x: x["rate"]["wear|1"], "rule", "wear60"), ("Wear limit", lambda x: x["n2"]["wear_limit"]["rate"], "rule", "wear_limit"),
              ("Wear limit per machine type", lambda x: x["n2"]["wear_limit_by_type"]["rate"], "rule", "wear_limit_by_type"), ("Gate that knows the failure mode", lambda x: x["n1"]["veto"], "oracle", None)]
    color = {"gate": BLUE, "rule": TEAL, "oracle": VIOLET}
    fig, ax = plt.subplots(figsize=(4.9, 2.95))
    y, at = 0.0, []
    for i, (name, get, kind, key) in enumerate(items):
        if i in (4, 8):
            y -= 0.5
        v = 100 * (base - np.array([get(x) for x in rows])) / base
        lo, hi = np.percentile(v[boot].mean(axis=1), [2.5, 97.5], axis=0)
        for ri, (r, mark, off) in enumerate(((5, "o", 0.24), (10, "s", 0.0), (20, "^", -0.24))):
            ax.plot([lo[ri], hi[ri]], [y + off] * 2, color=color[kind], lw=1.2, solid_capstyle="round", zorder=2)
            ax.plot(v[:, ri].mean(), y + off, marker=mark, ms=4.4, mfc=color[kind], mec="white", mew=0.5, ls="none", zorder=3)
        at.append(y)
        y -= 1.0
    ax.axvline(0, color=INK, lw=0.8, zorder=1)
    ax.set_yticks(at, [x[0] for x in items])
    ax.set_ylim(at[-1] - 0.6, 0.6)
    ax.set_xlim(-2.75, 1.0)
    ax.grid(axis="x", color="#d9dce1", lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    dress(ax, "Cost saved against the ungated policy (%)")
    ax.legend(handles=[Line2D([], [], color="#555b66", marker=m, ms=4.4, mec="white", mew=0.5, ls="none", label=f"Cost ratio {r}") for r, m in ((5, "o"), (10, "s"), (20, "^"))], prop=NOTE, frameon=False,
              loc="lower center", bbox_to_anchor=(0.36, 0.99), ncol=3, handletextpad=0.2, columnspacing=1.2)
    save(fig, "fig_saving")


if __name__ == "__main__":
    for name, fn in (("primary", fig_primary), ("mix", fig_mix), ("reversal", fig_reversal), ("faults", fig_faults), ("frontier", fig_frontier), ("saving", fig_saving)):
        if not A.only or name in A.only:
            fn()
    print("kaynaklar:")
    for s in sorted(set(SOURCES)):
        print("  ", s)
