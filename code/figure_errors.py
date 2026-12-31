"""Four-panel figure with the consequences of the four evaluation errors, drawn from the single records and not from counts.

    python code/figure_errors.py OUT_DIR
Tool replacement: (a) the 12 cost comparisons with the ungated policy in four steps, (b) failures that the mode-aware rule adds, 75 pool records per policy.
Multi-component repair: (c) the 24 test populations in the plane of the two acceptance limits, (d) distribution of the largest of 12 bootstrap statistics.
Every value is read from result files; the 100,000 bootstrap resamples are replayed and compared with the stored ones.
F08_LAYOUT=grid gives two rows of two panels; the default has panel (a) in full width.
"""
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from scipy.stats import gaussian_kde

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figures_base as B  # noqa: E402  (fonts, axes, and saving of the other figures)

plt, note, dress, save, ROOT, INK = B.plt, B.note, B.dress, B.save, B.ROOT, B.INK
E = ROOT / "experiments"
BLUE, TEAL, VIOLET, GRAY = "#1f5fa8", "#0a9c86", "#7a5fd0", "#8a8f98"
TAG = {1: "Tool replacement", 2: "Multi-component repair"}
SOFT_T, SOFT_V = "#e6f5f2", "#efecfa"

# ------------------------------------------------------------------ data
REACH = [p for p in (ROOT / "q1-audit/ress_r1_build/gen/m_reach.json", ROOT / "code/reach.json") if p.is_file()][0]                # project folder or public archive
reach = json.loads(REACH.read_text(encoding="utf-8"))
new = json.loads((E / "tool_renewal_plan/results/contrasts.json").read_text(encoding="utf-8"))["0"]["gates"]
SAME = {"abs_existing": "abs_top2", "counterfactual_reset": "wear_reset"}                                      # names of the two families in the later files
later = lambda k: "|".join([k.split("|")[0], SAME.get(k.split("|")[1], k.split("|")[1])])      # noqa: E731
assert len(reach) == 12 and {later(k) for k in reach} == set(new)
steps = {k: [-v[0], -v[2], -v[4], new[later(k)]["ungated"]["percent"]] for k, v in reach.items()}              # ungated minus gate, percent; above zero the gate is cheaper
cheaper = [sum(v[i] > 0 for v in steps.values()) for i in range(4)]
assert cheaper == [0, 6, 0, 0], cheaper

rows = list(csv.DictReader((E / "tool_shared_pools_rescored/processed/mechanism_corrected_evaluation_rows.csv").open(encoding="utf-8")))


def added(family, arm):
    s = [r for r in rows if r["ratio"] == "10" and r["family"] == family]
    assert len(s) == 75
    return np.array([float(r[f"{arm}_n_fail"]) - (400 - float(r[f"{arm}_n_prev"])) for r in s])


clouds = [("Ungated policy", added("signed_top", "ungated"), GRAY), ("Absolute top-2", added("abs_existing", "gate"), VIOLET), ("Wear reset", added("counterfactual_reset", "gate"), VIOLET),
          ("Signed top-k", added("signed_top", "gate"), TEAL), ("Signed share", added("signed_share", "gate"), TEAL)]
assert [round(float(v.mean()), 1) for _, v, _ in clouds] == [19.5, 21.4, 20.5, 3.0, 3.0]

cal = E / "multi_component_repair"
pops = [(s, float(m["nrmse"]), float(m["r2"])) for s, c in json.loads((cal / "metrics/cal1_decision.json").read_text(encoding="utf-8"))["cells"].items() for m in c["risk_metrics"].values()]
assert len(pops) == 24 and sum(n <= 0.10 for _, n, _ in pops) == 24 and sum(r >= 0.90 for _, _, r in pops) == 7


def replay():
    """Largest of the 12 statistics in every resample: studentized as run, and with the full-sample standard errors."""
    cfg = json.loads((cal / "config.lock.json").read_text(encoding="utf-8"))
    n_b, ns = int(cfg["bootstrap_replicates"]), cfg["namespaces"]["bootstrap"]
    own, fixed = np.zeros(n_b), np.zeros(n_b)
    for cell in cfg["cells"]:
        with np.load(cal / f"processed/validation_{cell}.npz", allow_pickle=False) as z:
            d = np.stack([np.asarray(z[f"cost_{c}"], float) - np.asarray(z["cost_signed"], float) for c in ("counter", "risk", "action")])
        d -= d.mean(axis=1, keepdims=True)
        n = d.shape[1]
        se = d.std(axis=1, ddof=1) / np.sqrt(n)
        for lo in range(0, n_b, 2000):
            idx = np.empty((2000, n), dtype=np.int64)
            for i in range(2000):
                raw = "|".join(str(p) for p in (ns, "cal1_precision", lo + i, cell)).encode("utf-8")
                idx[i] = np.random.default_rng(int.from_bytes(hashlib.sha256(raw).digest()[:8], "little") & 0xFFFFFFFF).integers(0, n, n)
            for j in range(3):
                x = d[j][idx]
                m, s = np.abs(x.mean(axis=1)), x.std(axis=1, ddof=1) / np.sqrt(n)
                own[lo:lo + 2000] = np.maximum(own[lo:lo + 2000], np.divide(m, s, out=np.zeros(2000), where=s > 1e-15))
                fixed[lo:lo + 2000] = np.maximum(fixed[lo:lo + 2000], m / se[j])
    stored = np.concatenate([np.load(b)["max_stats"] for b in sorted((cal / "bootstrap/cal1_precision").glob("*.npz"))])
    assert np.allclose(own, stored, rtol=1e-9, atol=0), "the replay differs from the stored resamples"
    q = float(np.quantile(own, 0.95)), float(np.quantile(fixed, 0.95))
    assert f"{q[0]:.2f}" == "130.80" and f"{q[1]:.3f}" == "3.087", q
    return own, fixed, q


# ------------------------------------------------------------------ drawing
def fade(ax, poly, color, top, low, vertical=True):
    """Fill a polygon with a color that fades from alpha top to alpha low."""
    lim = ax.get_xlim(), ax.get_ylim()
    g = np.linspace(0, 1, 256)
    img = np.ones((256, 256, 4))
    img[..., :3] = to_rgb(color)
    a = low + (top - low) * g
    img[..., 3] = a[:, None] if vertical else a[None, :]
    im = ax.imshow(img, extent=(0, 1, 0, 1), origin="lower", transform=ax.transAxes, aspect="auto", zorder=poly.get_zorder(), interpolation="bilinear")
    im.set_clip_path(poly.get_paths()[0], transform=ax.transData)
    poly.set_facecolor("none")
    ax.set_xlim(lim[0])
    ax.set_ylim(lim[1])


def tag(ax, text, color, x=0.0, y=1.045):
    ax.text(x, y, text, transform=ax.transAxes, ha="left", va="bottom", fontproperties=B.NOTE, fontsize=8, color="white", bbox={"boxstyle": "round,pad=0.28,rounding_size=0.5", "fc": color, "ec": "none"})


def panel_a(ax, drop, wide):
    x = np.arange(4.0)
    ax.set_xlim(-0.32, 3.86 if wide else 3.3)
    ax.set_ylim(-4.45, 2.15)
    ax.add_patch(Rectangle((-1, 0), 6, 4, fc=SOFT_T, ec="none", zorder=0))
    ax.add_patch(Rectangle((0.5, -9), 2, 12, fc=SOFT_V, ec="none", alpha=0.85, zorder=0.5))
    for side in "xy":
        B.declare_clip(ax, side, "colored bands behind the data reach beyond the panel")
        assert -0.32 < x.min() and x.max() < ax.get_xlim()[1] and all(-4.45 < q < 2.15 for v in steps.values() for q in v)
    ax.axhline(0, color=INK, lw=0.9, zorder=2)
    t = np.linspace(0, 1, 60)
    s = 3 * t ** 2 - 2 * t ** 3
    for k, v in sorted(steps.items(), key=lambda q: "signed" in q[0]):
        signed = "signed" in k
        color, lw, al, z = (TEAL, 1.7, 0.95, 4) if signed else (GRAY, 1.0, 0.75, 3)
        for i in range(3):
            if signed:
                ax.plot(x[i] + t, v[i] + (v[i + 1] - v[i]) * s, color=color, lw=6, alpha=0.07, solid_capstyle="butt", zorder=2.5)
            ax.plot(x[i] + t, v[i] + (v[i + 1] - v[i]) * s, color=color, lw=lw, alpha=al, ls="-" if i < 2 else (0, (3.2, 1.6)), solid_capstyle="round", zorder=z)
        ax.plot(x, v, ls="none", marker="o", ms=5.2 if signed else 3.6, mfc=color, mec="white", mew=0.7, zorder=z + 1)
    ax.set_xticks(x, ["Renewal rule,\nshared pools", "Mode-aware rule,\nscores only", "Mode-aware rule,\nscores and selection", "Renewal rule,\n200 replicates"] if wide else
                  ["Renewal\nrule", "Mode-aware\nscores", "Mode-aware\nthresholds", "Renewal rule,\nnew data"])
    ax.set_yticks([-4, -3, -2, -1, 0, 1, 2])
    dress(ax, None, "Ungated minus gate (% of ungated)", "a", drop)
    ax.tick_params(axis="x", length=0)
    ax.spines["bottom"].set_visible(False)
    note(ax, 3.82 if wide else -0.27, 1.98 if wide else 0.14, "gate appears cheaper", fontsize=7.5, color="#0b7566", va="top" if wide else "bottom", ha="right" if wide else "left")
    note(ax, 3.82 if wide else -0.27, -4.32, "gate costlier", fontsize=7.5, color="#5b626d", va="bottom", ha="right" if wide else "left")
    note(ax, 1.0, 1.66, "six comparisons change sign", fontsize=8, color="#0b7566", ha="center", va="bottom")
    if wide:
        note(ax, 3.12, np.mean([v[3] for k, v in steps.items() if "signed" in k]), "Signed gates", fontsize=8, color="#0b7566", va="center")
        note(ax, 3.12, -0.66, "Absolute top-2,\nwear reset", fontsize=8, color="#5b626d", va="center")
    else:
        ax.legend(handles=[Line2D([], [], color=TEAL, lw=1.7, marker="o", ms=4.6, mec="white", mew=0.6, label="Signed gates"), Line2D([], [], color=GRAY, lw=1.0, marker="o", ms=3.4, mec="white", mew=0.6, label="Other gates")],
                  prop=B.NOTE, frameon=False, loc="lower right", bbox_to_anchor=(1.02, 0.99), ncol=2, handlelength=1.6, columnspacing=1.2, handletextpad=0.5)


def panel_b(ax, drop):
    rng = np.random.default_rng(5)
    ax.set_xlim(-0.8, 54)
    ax.set_ylim(-0.62, 5.12)
    note(ax, 53.5, 4.78, "mean", fontsize=7.5, color="#5b626d", va="center", ha="right")
    for y, (name, v, color) in zip(range(4, -1, -1), clouds):
        g = np.linspace(max(v.min() - 3, 0.0), v.max() + 3, 300)
        k = gaussian_kde(v, bw_method=0.42)(g)
        h = 0.60 * k / k.max()
        p = ax.fill_between(g, y + 0.06, y + 0.06 + h, fc=color, ec="none", zorder=2, alpha=0.30)
        p.set_facecolor((*to_rgb(color), 0.34))
        ax.plot(g, y + 0.06 + h, color=color, lw=0.9, zorder=3)
        ax.plot(v + rng.uniform(-0.28, 0.28, len(v)), y - 0.17 + rng.uniform(-0.125, 0.125, len(v)), ls="none", marker="o", ms=1.9, mfc=color, mec="none", alpha=0.55, zorder=3)
        m = float(v.mean())
        ax.plot([m, m], [y - 0.31, y + 0.06 + h[np.argmin(np.abs(g - m))]], color=INK, lw=1.0, zorder=4)
        note(ax, 53.5, y + 0.12, f"{m:.1f}", fontsize=8, va="center", ha="right")
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.set_yticks(range(4, -1, -1), [c[0].replace(" ", "\n", 1) for c in clouds], linespacing=1.05)
    note(ax, 53.5, -0.42, "cost ratio 10", fontsize=7.5, color="#5b626d", va="center", ha="right", zorder=5, bbox={"boxstyle": "round,pad=0.08", "fc": "white", "ec": "none"})
    dress(ax, "Added failures\nper 400 tools", None, "b", drop)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color="#e3e6ea", lw=0.5)
    ax.set_axisbelow(True)


def panel_c(ax, drop):
    ax.set_xlim(0, 0.112)
    ax.set_ylim(0.545, 1.06)
    ax.add_patch(Rectangle((0, 0.90), 0.10, 0.2, fc=SOFT_T, ec="none", zorder=0))
    ax.add_patch(Rectangle((0, 0), 0.10, 0.90, fc=SOFT_V, ec="none", zorder=0))
    assert all(0 < n < 0.112 and 0.545 < r < 1.06 for _, n, r in pops)
    for side in "xy":
        B.declare_clip(ax, side, "colored areas and curves of equal r2/v leave the panel; all 24 populations are inside")
    x = np.linspace(0, 0.112, 200)
    for ratio in (10, 40, 60, 100):
        ax.plot(x, 1 - ratio * x ** 2, color=INK, lw=0.7, alpha=0.55, zorder=1.5)
        if ratio > 10:
            at = np.sqrt((1 - 0.572) / ratio)
            ax.text(at, 0.572, str(ratio), fontproperties=B.NOTE, fontsize=6.8, color="#4a525d", va="center", ha="center", zorder=3, bbox={"boxstyle": "round,pad=0.12", "fc": "#f7f5fd", "ec": "none"})
    note(ax, 0.0985, 0.957, "r²/v = 10", fontsize=6.8, color="#4a525d", va="bottom", ha="right")
    ax.plot([0.10, 0.10], [0.545, 1.06], color=INK, lw=1.0, ls=(0, (4, 2)), zorder=2)
    ax.plot([0, 0.112], [0.90, 0.90], color=INK, lw=1.0, ls=(0, (4, 2)), zorder=2)
    for cell, mark in zip("ABCD", ("o", "s", "^", "D")):
        for ok, color in ((True, TEAL), (False, VIOLET)):
            q = [(n, r) for c, n, r in pops if c == cell and (r >= 0.90) == ok]
            if q:
                ax.plot(*zip(*q), ls="none", marker=mark, ms=4.7 if mark != "D" else 4.0, mfc=color, mec="white", mew=0.5, alpha=0.88, zorder=4)
    note(ax, 0.0025, 1.017, "7 pass both limits", fontsize=7.5, color="#0b7566", va="bottom")
    note(ax, 0.0025, 0.556, "17 pass\nthe NRMSE\nlimit only", fontsize=7.5, color="#5a43ad", va="bottom", linespacing=1.12)
    ax.set_xticks([0, 0.05, 0.10], ["0", "0.05", "0.10"])
    ax.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
    dress(ax, "NRMSE of the\nrisk model", "R²", "c", drop)
    ax.legend(handles=[Line2D([], [], ls="none", marker=m, ms=4.6, mfc="#5b626d", mec="white", mew=0.5, label=c) for c, m in zip("ABCD", ("o", "s", "^", "D"))], prop=B.NOTE, frameon=False,
              loc="lower left", bbox_to_anchor=(-0.045, 0.30), ncol=1, handletextpad=0.02, labelspacing=0.22, borderpad=0.1)


def panel_d(ax, drop, data):
    own, fixed, q = data
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1, 6000)
    ax.set_ylim(2e-4, 1.9)
    for side in "xy":
        B.declare_clip(ax, side, "maxima above 6,000 come from rounding residues and are labeled as off scale; below 1 and below 0.02% the curves are not drawn")
    share = lambda v: (np.sort(v), 1 - np.arange(len(v)) / len(v))      # noqa: E731
    x, y = share(own)
    keep = np.unique(np.concatenate([np.arange(0, len(x), 200), np.arange(len(x) - 1500, len(x))]))
    x, y = x[keep], y[keep]
    p = ax.fill_between(x, 2e-4, y, ec="none", zorder=1.2)
    fade(ax, p, VIOLET, 0.42, 0.04)
    ax.plot(x, y, color=VIOLET, lw=1.9, zorder=4)
    x2, y2 = share(fixed)
    keep = np.unique(np.concatenate([np.arange(0, len(x2), 50), np.arange(len(x2) - 400, len(x2))]))
    x2, y2 = x2[keep], y2[keep]
    p = ax.fill_between(x2, 2e-4, y2, ec="none", zorder=1.4)
    fade(ax, p, TEAL, 0.38, 0.06)
    ax.plot(x2, y2, color=TEAL, lw=1.9, zorder=4)
    ax.axhline(0.05, color=INK, lw=0.8, ls=(0, (4, 2)), zorder=2)
    note(ax, 5600, 0.043, "5%", fontsize=7.5, ha="right", va="top")
    for v, color, text, ha, dx in ((q[0], VIOLET, "130.80", "left", 1.18), (q[1], TEAL, "3.09", "left", 1.22)):
        ax.plot([v, v], [2e-4, 0.05], color=color, lw=0.9, zorder=3)
        ax.plot(v, 0.05, marker="o", ms=6.2, mfc="white", mec=color, mew=1.6, zorder=6)
        note(ax, v * dx, 0.066, text, fontsize=8.5, color=color, ha=ha, va="bottom")
    note(ax, 5600, 0.30, "studentized,\nas run", fontsize=7.5, color="#5a43ad", va="center", ha="right")
    note(ax, 5.8, 0.0011, "fixed\ndenominators", fontsize=6.7, color="#0b7566", va="center", ha="left", zorder=5, bbox={"boxstyle": "round,pad=0.10", "fc": "#f3f0fb", "ec": "none"})
    residue = float(np.mean(own > 1e6))                                # denominators that are rounding residues give values beyond every scale
    assert int((own > 1e6).sum()) == int((own > 6000).sum()) == 528, residue      # Section S11: 528 resamples with such a denominator
    note(ax, 5600, residue * 0.80, "rounding\nresidues,\noff scale", fontsize=6.7, color="#5a43ad", va="top", ha="right")
    ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
    ax.set_yticks([1, 0.1, 0.01, 0.001], ["100%", "10%", "1%", "0.1%"])
    ax.minorticks_off()
    dress(ax, "Largest of\n12 |t| values", "Resamples above", "d", drop)


data = replay()
if os.environ.get("F08_LAYOUT", "hero") == "grid":
    fig, axes = plt.subplots(2, 2, figsize=(B.W, 5.7), gridspec_kw={"hspace": 0.62, "wspace": 0.42, "width_ratios": [1.12, 1]})
    panel_a(axes[0, 0], -0.235, False)
    panel_b(axes[0, 1], -0.235)
    panel_c(axes[1, 0], -0.235)
    panel_d(axes[1, 1], -0.235, data)
    for ax, t in ((axes[0, 0], 1), (axes[0, 1], 1), (axes[1, 0], 2), (axes[1, 1], 2)):
        tag(ax, TAG[t], BLUE if t == 1 else "#34495e")
else:
    fig = plt.figure(figsize=(B.W, 5.75))
    gs = fig.add_gridspec(2, 5, height_ratios=[1.02, 1], hspace=0.50, wspace=0, width_ratios=[1.00, 0.84, 0.95, 0.91, 1.12])
    a, b, c, d = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 2]), fig.add_subplot(gs[1, 4])
    panel_a(a, -0.205, True)
    panel_b(b, -0.305)
    panel_c(c, -0.305)
    panel_d(d, -0.305, data)
    for ax, t in ((a, 1), (b, 1), (c, 2), (d, 2)):
        tag(ax, TAG[t], BLUE if t == 1 else "#34495e", x=0.0)
save(fig, os.environ.get("F08_NAME", "fig_evaluation_defect_audit"))
