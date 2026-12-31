"""Data figures of the revised article for the results under the renewal rule. Reads result files only; prints every resolved path.

    python code/figures_main.py OUT_DIR [--only NAME ...]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figures_base as B  # noqa: E402  (fonts, colors, axes, and saving of the first figures)

plt, Line2D, note, dress, save, read = B.plt, B.Line2D, B.note, B.dress, B.save, B.read
INK, BLUE, TEAL, VIOLET, GRAY, NOTE, W, RATIOS = B.INK, B.BLUE, B.TEAL, B.VIOLET, B.GRAY, B.NOTE, B.W, B.RATIOS
V2 = B.ROOT / "experiments/tool_renewal_plan/results"
F1, F2 = B.A.faults, B.A.faults2
FAM = ["abs_top2", "signed_top", "signed_share", "wear_reset"]
NAME = {"abs_top2": "Absolute top-2", "signed_top": "Signed top-k", "signed_share": "Signed share", "wear_reset": "Wear reset"}
GRID = dict(color="#d9dce1", lw=0.5)


def layout():
    y, pos = 0.0, {}
    for r in RATIOS:
        for f in FAM:
            pos[(r, f)] = y
            y -= 1.0
        y -= 0.7
    return pos


def fig_rules():
    e, a = read(V2, "exact.json"), read(V2, "audit.json")
    fig = plt.figure(figsize=(W, 2.2))
    axes = B.spaced(fig, [1, 1, 1.02], [0.63, 0.74])
    for ax, kind, letter in ((axes[0], "renewal", "a"), (axes[1], "stays", "b")):
        t = e["10"]["by_wear_limit"]
        g = np.array(sorted(int(x) for x in t))
        if kind == "stays":
            ax.plot(g, [1000 * t[str(x)]["renewal"] for x in g], color=TEAL, lw=1.4, ls=(0, (1.2, 1.2)), zorder=2)
        ax.plot(g, [1000 * t[str(x)]["mode_aware"] for x in g], color=VIOLET, lw=1.4, ls=(0, (4, 2)), zorder=2)
        ax.plot(g, [1000 * t[str(x)][kind] for x in g], color=INK, lw=1.5, zorder=3)
        q = a["10"][kind]
        ax.plot([int(x) for x in q], [1000 * v["running"] for v in q.values()], marker="o", ms=3.6, mfc="white", mec=INK, mew=0.9, ls="none", zorder=4)
        ax.set_xlim(95, 245)
        ax.set_ylim(228, 338)
        ax.set_xticks([100, 140, 180, 220])
        ax.grid(axis="y", **GRID)
        ax.set_axisbelow(True)
        dress(ax, "Wear limit (min)", "Cost per 1000 cycles" if letter == "a" else None, letter, -0.27)
        note(ax, 0.5, 1.02, "New tool after every failure" if letter == "a" else "Tool stays after a shock", transform=ax.transAxes, ha="center", va="bottom", fontsize=8)
    h = [Line2D([], [], color=INK, lw=1.5, label="Exact long-run cost"), Line2D([], [], marker="o", ms=3.6, mfc="white", mec=INK, mew=0.9, ls="none", label="Running machines"),
         Line2D([], [], color=VIOLET, lw=1.4, ls=(0, (4, 2)), label="Mode-aware rule"), Line2D([], [], color=TEAL, lw=1.4, ls=(0, (1.2, 1.2)), label="Renewal rule, where different")]
    fig.legend(handles=h, prop=NOTE, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.965), ncol=4, handlelength=2.0, columnspacing=1.6, handletextpad=0.5)
    ax, p_over_k, x = axes[2], {5: 1.1 / 5.5, 10: 1.1 / 10.5, 20: 1.1 / 20.5}, np.linspace(0, 0.999, 1500)
    for r, color, shade in ((5, BLUE, 0.10), (10, TEAL, 0.14), (20, VIOLET, 0.20)):
        q = p_over_k[r]
        y, on = np.minimum(q / (1 - x), 1.0), x < 1 - q
        ax.fill_between(100 * x[on], 0, 100 * y[on], color=color, alpha=shade, lw=0, zorder=1)
        ax.plot(100 * x[on], 100 * y[on], color=color, lw=1.5, zorder=3)
    for r, at in ((5, (24, 34)), (10, (45, 26)), (20, (62, 8.5))):
        note(ax, *at, f"{r}", ha="center", va="center", fontsize=7.5)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xticks([0, 50, 100])
    ax.set_yticks([0, 50, 100])
    dress(ax, "Mean lead (% of mean life)", "Actions before TWF or OSF (%)", "c", -0.27)
    note(ax, 0.5, 1.02, "Rules disagree below a curve", transform=ax.transAxes, ha="center", va="bottom", fontsize=8)
    for t in fig.findobj(plt.Text):                                       # printed at 7.0 to 8.6 pt in the full text width
        t.set_fontsize(t.get_fontsize() - 0.93)
    save(fig, "fig_rules")


def forest(ax, data, pos, limits):
    for name, color, marker, off in (("matched", BLUE, "o", 0.16), ("wear", TEAL, "s", -0.16)):
        for (r, f), y in pos.items():
            m, lo, hi = data(r, f, name)
            ax.plot([lo, hi], [y + off] * 2, color=color, lw=1.3, solid_capstyle="round", zorder=2)
            ax.plot(m, y + off, marker=marker, ms=4.4, mfc=color, mec="white", mew=0.5, ls="none", zorder=3)
    ax.axvline(0, color=INK, lw=0.8, zorder=1)
    ax.set_xlim(*limits)
    ax.set_ylim(min(pos.values()) - 0.7, 0.9)
    ax.grid(axis="x", **GRID)
    ax.set_axisbelow(True)


def fig_primary():
    c, run, pos = read(V2, "confirmatory.json")["cells"], read(V2, "running.json" if (V2 / "running.json").is_file() else "running_partial.json"), layout()
    a = lambda r, f, k: (c[f"{r}|{f}"][k]["percent"], *c[f"{r}|{f}"][k]["ci"])  # noqa: E731
    b = lambda v: (lambda r, f, k: run[v]["contrasts"][f"{r}|{f}"][k][:3])  # noqa: E731
    fig = plt.figure(figsize=(W, 4.1))
    axes = B.spaced(fig, [1, 1, 1.35], [0.37, 0.37])
    for ax, data, title, lim, letter in ((axes[0], a, "Episodes, renewal rule", (-4.6, 0.7), "a"), (axes[1], b("new_tool"), "Running, new tool", (-4.6, 0.7), "b"), (axes[2], b("tool_stays"), "Running, tool stays", (-12.6, 1.1), "c")):
        forest(ax, data, pos, lim)
        assert all(lim[0] < v < lim[1] for r, f in pos for k in ("matched", "wear") for v in data(r, f, k)), f"a point of panel ({letter}) lies outside the axis"
        ax.set_xticks([-4, -2, 0] if letter != "c" else [-12, -8, -4, 0])
        dress(ax, "Control minus gate (%)", None, letter, -0.155)
        note(ax, 0.5, 1.005, title, transform=ax.transAxes, ha="center", va="bottom", fontsize=8.5)
        if letter != "a":
            ax.set_yticks([])
    axes[0].set_yticks(list(pos.values()), [NAME[f] for _, f in pos])
    for r in RATIOS:
        note(axes[2], 1.02, np.mean([pos[(r, f)] for f in FAM]), f"Cost ratio {r}", transform=axes[2].get_yaxis_transform(), rotation=270, ha="left", va="center")
    fig.legend(handles=[Line2D([], [], color=q, marker=m, ms=4.4, mec="white", mew=0.5, lw=1.3, label=t) for q, m, t in ((BLUE, "o", "Validation-matched threshold"), (TEAL, "s", "Wear gate"))], prop=NOTE, frameon=False,
               loc="lower center", bbox_to_anchor=(0.5, 0.935), ncol=2, handlelength=1.6, columnspacing=1.6)
    save(fig, "fig_primary")


def fig_least():
    d = read(V2, "levels.json")["0"]
    items = [("wear|1", "Wear gate, 60 candidates", TEAL), ("wear_limit", "Wear limit", TEAL), ("ungated", "Ungated policy", TEAL), ("wear_limit_by_type", "Wear limit per product type", TEAL), ("age_limit", "Age limit", TEAL),
             ("gate|3", "Wear reset gate", BLUE), ("gate|0", "Absolute top-2 gate", BLUE), ("gate|1", "Signed top-k gate", BLUE), ("gate|2", "Signed share gate", BLUE)]
    fig, ax = plt.subplots(figsize=(4.9, 2.75))
    y, at = 0.0, []
    for i, (key, _, color) in enumerate(items):
        y -= 0.5 if i == 5 else 0
        for r, mark, off in ((5, "o", 0.24), (10, "s", 0.0), (20, "^", -0.24)):
            m, lo, hi = d[str(r)]["policies"][key]
            ax.plot([lo, hi], [y + off] * 2, color=color, lw=1.2, solid_capstyle="round", zorder=2)
            ax.plot(m, y + off, marker=mark, ms=4.4, mfc=color, mec="white", mew=0.5, ls="none", zorder=3)
        at.append(y)
        y -= 1.0
    ax.axvline(0, color=INK, lw=1.0, zorder=1)
    ax.set_yticks(at, [x[1] for x in items])
    ax.set_ylim(at[-1] - 0.6, 0.6)
    ax.set_xlim(-0.15, 7.2)
    ax.grid(axis="x", **GRID)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    dress(ax, "Cost above the least possible cost (%)")
    ax.legend(handles=[Line2D([], [], color="#555b66", marker=m, ms=4.4, mec="white", mew=0.5, ls="none", label=f"Cost ratio {r}") for r, m in ((5, "o"), (10, "s"), (20, "^"))], prop=NOTE, frameon=False,
              loc="lower center", bbox_to_anchor=(0.36, 0.99), ncol=3, handletextpad=0.2, columnspacing=1.2)
    save(fig, "fig_least")


def fig_mix():
    d, o = read(V2, "levels.json"), read(V2, "outcomes.json")
    share = [100 * o[s]["share"] for s in "012"]
    fig = plt.figure(figsize=(W, 2.7))
    axes = B.spaced(fig, [1.05, 1], [0.76])
    ax = axes[0]
    for key, label, color, marker, dx in (("gate|1", "Signed top-k gate", BLUE, "o", 0), ("gate|0", "Absolute top-2 gate", GRAY, "^", -0.5), ("gate|3", "Wear reset gate", VIOLET, "D", 0.5), ("ungated", "Ungated policy", INK, "s", 0), ("wear|1", "Wear gate", TEAL, "v", 0)):
        v = np.array([d[s]["10"]["policies"][key] for s in "012"])
        x = np.array(share) + dx
        ax.plot(x, v[:, 0], color=color, lw=1.4, marker=marker, ms=4.4, mec="white", mew=0.5, zorder=3, label=label)
        for q, (_, lo, hi) in zip(x, v):
            ax.plot([q, q], [lo, hi], color=color, lw=0.9, zorder=2)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlim(15, 54)
    ax.set_ylim(-0.6, 21)
    ax.grid(axis="y", **GRID)
    ax.set_axisbelow(True)
    dress(ax, "Failures from tool wear or overstrain (%)", "Cost above the least cost (%)", "a", -0.27)
    ax.legend(prop=NOTE, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.06), handlelength=1.5, handletextpad=0.5, labelspacing=0.35)
    ax, y, at = axes[1], 0.0, []
    names = ["Full effect", "Fails in 25%", "Fails in 50%", "Notice of 2 cycles", "Notice of 5 cycles"]
    for ci in range(5):
        for k, color, off in (("matched", BLUE, 0.17), ("wear", TEAL, -0.17)):
            v = [o["0"]["e5"][f"{ci}|{r}|{f}"][k][0] for r in RATIOS for f in range(4)]
            ax.plot([min(v), max(v)], [y + off] * 2, color=color, lw=2.8, solid_capstyle="butt", zorder=3)
        at.append(y)
        y -= 1.0
    ax.axvline(0, color=INK, lw=0.8, zorder=1)
    ax.set_yticks(at, names)
    ax.set_ylim(at[-1] - 0.7, 0.7)
    ax.set_xlim(-12.8, 0.8)
    ax.grid(axis="x", **GRID)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    dress(ax, "Control minus gate (%)", None, "b", -0.27)
    ax.legend(handles=[Line2D([], [], color=BLUE, lw=2.8, label="Validation-matched threshold"), Line2D([], [], color=TEAL, lw=2.8, label="Wear gate")], prop=NOTE, frameon=False, loc="lower center", bbox_to_anchor=(0.45, 0.99), ncol=2,
              handlelength=1.2, columnspacing=1.2, handletextpad=0.5)
    save(fig, "fig_mix")


def fig_faults():
    d1, d2, rnd = read(F1, "summary.json")["table"], read(F2, "summary.json")["table"], read(F2, "first_random_cases.json")
    names = {"S1": "Tool replacement", "S2": "k-out-of-n repair", "S3": "Age replacement", "S4": "Gamma deterioration", "S5": "Two-unit system", "S6": "Cold standby", "S7": "Imperfect repair", "S8": "Group replacement"}
    y = {"S1": 0, "S2": -1, "S3": -2, "S4": -3, "S5": -4, "S6": -5.6, "S7": -6.6, "S8": -7.6}
    fig, axes = plt.subplots(1, 3, figsize=(W, 3.1), sharey=True, gridspec_kw={"wspace": 0.10})
    marks = {"tests": dict(marker="o", ms=5.6, mfc="white", mec=GRAY, mew=1.3), "expected": dict(marker="D", ms=4.4, mfc=TEAL, mec="white", mew=0.5), "first": dict(marker="o", ms=5.6, mfc="white", mec=BLUE, mew=1.3),
             "improved": dict(marker="o", ms=5.6, mfc=BLUE, mec="white", mew=0.5)}
    for ax, (g, title), letter in zip(axes, (("account", "Accounting"), ("accept", "Thresholds"), ("infer", "Inference")), "abc"):
        ax.axvline(80, color=INK, lw=0.7, ls=(0, (4, 3)), zorder=1)
        for s in y:
            row = next((r for r in (d1 if s < "S6" else d2) if r["system"] == s and r["stage"] == g), None)
            if row is None or row["relevant"] == 0:
                if g == "infer" and s >= "S6":
                    continue
                note(ax, 50, y[s], "not applicable" if row is None else "no relevant fault", ha="center", va="center", color=GRAY)
                continue
            n = row["relevant"]
            v = {"tests": row["p1"], "first": row["p2"]} if s < "S6" else {"tests": row["E"], "expected": row["E+"], "first": row["C1"], "improved": row["C2"]}
            if s < "S6" and g == "account":
                v["expected"] = rnd["by_system"][s]
            ax.plot([100 * min(v.values()) / n, 100 * max(v.values()) / n], [y[s]] * 2, color="#c5cad3", lw=1.6, zorder=2)
            for k, z in (("tests", 3), ("first", 4), ("improved", 5), ("expected", 6)):
                if k in v:
                    ax.plot(100 * v[k] / n, y[s] + (0.17 if k == "expected" else 0), ls="none", zorder=z, **marks[k])
            note(ax, 111, y[s], f"{n}", ha="center", va="center", fontsize=7.5, color="#5a626e")
        ax.set_xlim(-4, 117)
        note(ax, 111, 0.62, "Faults", ha="center", va="bottom", fontsize=7, color="#5a626e")
        ax.set_ylim(-8.2, 0.7)
        ax.set_xticks([0, 50, 100])
        ax.grid(axis="x", color="#e3e6ea", lw=0.5)
        ax.set_axisbelow(True)
        dress(ax, "Faults found (%)", None, letter, -0.20)
        note(ax, 0.42, 1.02, title, transform=ax.transAxes, ha="center", va="bottom", fontsize=8.5)
        if letter != "a":
            ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(list(y.values()), [names[s] for s in y])
    fig.legend(handles=[Line2D([], [], ls="none", label=t, **marks[k]) for k, t in (("tests", "Established tests"), ("expected", "Random cases with expected values"), ("first", "Checks, basic"), ("improved", "Checks, improved"))],
               prop=NOTE, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.955), ncol=4, handletextpad=0.3, columnspacing=1.3)
    save(fig, "fig_faults")


if __name__ == "__main__":
    for name, fn in (("rules", fig_rules), ("primary", fig_primary), ("least", fig_least), ("mix", fig_mix), ("faults", fig_faults)):
        if not B.A.only or name in B.A.only:
            fn()
    print("kaynaklar:")
    for s in sorted(set(B.SOURCES)):
        print("  ", s)
