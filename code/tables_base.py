"""Tables of the revised article and supplement, written from result files.

    python code/tables_base.py OUT_DIR [--nested DIR] [--faults DIR] [--old DIR]

Every number comes from a result file or from the tables of the submitted supplement (`--old`), whose values stay unchanged.
"""
import argparse
import csv
from decimal import ROUND_HALF_UP, Decimal
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--nested", default=str(EXP / "tool_mode_aware_plan/results"))
ap.add_argument("--faults", default=str(EXP / "seeded_faults_1/results"))
ap.add_argument("--side", default=str(EXP / "tool_side_analyses/results"))
ap.add_argument("--old", default=str(ROOT / "old_tables"))
ap.add_argument("--extra", default=str(EXP / "tool_rule_audit/results"))
ap.add_argument("--faults2", default=str(EXP / "seeded_faults_2/results"))
ap.add_argument("--only", nargs="*")
A = ap.parse_args()
OUT = Path(A.out)
OUT.mkdir(parents=True, exist_ok=True)
FAM = ["abs_existing", "signed_top", "signed_share", "counterfactual_reset"]
NAME = {"abs_existing": "Absolute top-2", "signed_top": "Signed top-$k$", "signed_share": "Signed share", "counterfactual_reset": "Wear reset"}
RATIOS = [5, 10, 20]
MODES = ["TWF", "OSF", "HDF", "PWF", "RNF"]
SYSTEM = {"S1": "Tool replacement", "S2": "$k$-out-of-$n$ repair", "S3": "Age replacement", "S4": "Gamma deterioration", "S5": "Two-unit system"}
STAGE = {"account": "Accounting", "control": "Control", "accept": "Thresholds", "infer": "Inference"}


def read(folder, name):
    return json.loads((Path(folder) / name).read_text(encoding="utf-8"))


def num(x, d=2, plus=False):
    x = Decimal(repr(round(float(x), 10))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)   # decimal half-up, not binary
    s = f"{x:+.{d}f}" if plus else f"{x:.{d}f}"
    if float(s) == 0:
        s = s.lstrip("+-")
    return f"${s}$" if s[0] in "+-" else s


def ci(v, key="percent", d=2):
    lo, hi = v["percent_ci" if key == "percent" else "ci"]
    return f"{num(v[key], d)} [{num(lo, d)}, {num(hi, d)}]"


def pv(p):
    return "$<0.0001$" if p < 1e-4 else f"{p:.4f}" if p < 0.1 else f"{p:.2f}"


def table(name, caption, label, spec, head, rows, notes=None, size="small", star=False, place="htbp", stretch=None, full=False, sep=None):
    env = "table*" if star else "table"
    open_, close = (f"\\begin{{tabular*}}{{\\textwidth}}{{@{{\\extracolsep{{\\fill}}}}{spec}@{{}}}}", "\\end{tabular*}") if full else (f"\\begin{{tabular}}{{@{{}}{spec}@{{}}}}", "\\end{tabular}")
    t = [f"\\begin{{{env}}}[{place}]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}", f"\\{size}"]
    if sep:
        t.append(f"\\setlength{{\\tabcolsep}}{{{sep}}}")
    if stretch:
        t.append(f"\\renewcommand{{\\arraystretch}}{{{stretch}}}")
    t += [open_, "\\toprule", *head, "\\midrule", *rows, "\\bottomrule", close]
    if notes:
        t += ["\\begin{minipage}{\\linewidth}", "\\footnotesize\\itshape\\setlength{\\parindent}{0pt}", f"Notes. {notes}", "\\end{minipage}"]
    t.append(f"\\end{{{env}}}")
    (OUT / f"{name}.tex").write_text("\n".join(t) + "\n", encoding="utf-8", newline="\n")
    print("yazildi:", name)


def line(*cells):
    return " & ".join(str(c) for c in cells) + r" \\"


def by_ratio(fn):
    """Rows of the 12 combinations with a small gap between the cost ratios."""
    rows = []
    for r in RATIOS:
        for f in FAM:
            rows.append(line(r if f == FAM[0] else "", NAME[f], *fn(r, f)))
        if r != RATIOS[-1]:
            rows.append(r"\addlinespace")
    return rows


# ------------------------------------------------------------------ tables taken over from the submitted supplement

_old = None


def old_body(label):
    """Rows between midrule and bottomrule of a submitted table, with the present names of the gate families."""
    global _old
    if _old is None:
        _old = "".join((Path(A.old) / f).read_text(encoding="utf-8") for f in ("SCI-f08-predictive_maintenance_twin_supplementary.tex", "e5r1_supplement_tables.tex"))
    i = _old.index(f"\\label{{{label}}}")
    body = _old[_old.index("\\midrule", i) + 8:_old.index("\\bottomrule", i)].strip()
    for a, b in (("Signed top-2", "Signed top-2"), ("Signed top &", "Signed top-$k$ &"), ("Counterfactual reset", "Wear reset"), ("$^{\\dagger}$", "$^{\\mathrm{a}}$"), ("\\midrule", "\\midrule")):
        body = body.replace(a, b)
    return re.sub(r"(?<![\w$.\-\[,{^])-(\d)", r"$-$\1", body).split("\n")


def carried():
    table("s_risk", "Discrimination and calibration of the failure-risk models over five splits.", "tab:risk", "llllll", [line("Target", "Model", "AUROC", "Average precision", "F$_1$ at 0.5", "ECE")], old_body("tab:risk"),
          "Values are means $\\pm$ population standard deviations over five stratified splits. AUROC denotes the area under the receiver operating characteristic curve; ECE, expected calibration error; LR, logistic regression; RF, random forest; HGB, histogram gradient boosting. RNF occurs at random and serves as a check.", "footnotesize")
    table("s_rul", "Tool-life prediction in the simpler simulator over five seeds.", "tab:rul", "lcccccc", [line("Model", "RMSE [cycles]", "MAE [cycles]", "Accuracy at 0.3", "at 0.5", "at 0.9", "Horizon")], old_body("tab:rul"),
          "Accuracy is the $\\alpha$--$\\lambda$ accuracy at the given share of the life with $\\alpha=0.3$; horizon, the relative prognostic horizon; HGBR, histogram gradient boosting regressor; MLP, multilayer perceptron. Values are means $\\pm$ population standard deviations.", "footnotesize", sep="4pt")
    table("s_cmapss", "Prediction errors on the official C-MAPSS test engines.", "tab:cmapss", "llrrrrrrrrr", [r"Subset & \shortstack{Train/\\test} & \shortstack{Const.\\RMSE} & \shortstack{Ridge\\RMSE} & \shortstack{HGBR\\RMSE} & \shortstack{RF\\RMSE} & \shortstack{HGBR\\MAE} & \shortstack{HGBR/RF\\score} & \shortstack{HGBR\\over} & \shortstack{HGBR\\W10/W20} & \shortstack{Time\\{}[s]} \\"],
          old_body("tab:cmapss"), "Const. predicts the median life; over, share of overestimated lives; W10/W20, shares within 10 and 20 cycles; score, asymmetric score. MAE, over, W10/W20, and time refer to HGBR. Values with $\\pm$ are means and sample standard deviations over three seeds.", "tiny", sep="2.4pt")
    table("s_shap", "Agreement and stability of attributions for each failure mode over five splits.", "tab:shap", "llcccc", [line("Mode", "Documented inputs", "Positive records", "Hit rate", "Overlap of top three", "Rank correlation")], old_body("tab:shap"),
          "Values are means $\\pm$ population standard deviations over five splits. RNF occurs at random and has no documented input.", "footnotesize")
    rows = old_body("tab:e5-all-tests")
    e5 = []

    def add(caption, label, spec, head, notes, size="scriptsize", sep="4pt"):
        nonlocal e5
        table("tmp", caption, label, spec, head, old_body(label), notes, size, sep=sep, place="p" if label in ("tab:e5-all-tests",) else "htbp")
        e5.append((OUT / "tmp.tex").read_text(encoding="utf-8"))
        (OUT / "tmp.tex").unlink()
    assert len([r for r in rows if "&" in r]) == 48
    add("The 48 planned tests of the shared pools under the mode-aware rule.", "tab:e5-all-tests", "llllrrr", [line("Family", "Ratio", "Control", "Outcome", "Gate minus control", "Raw $p$", "Holm $p$")],
        "Matched denotes the threshold with the closest action count in each evaluation pool. Tests are two-sided Wilcoxon signed-rank tests over 15 pools. The table holds 38 different vectors of differences, because some selections coincide. Negative differences favor the gate.")
    add("Paired location estimates of gate minus matched threshold in the shared pools.", "tab:e5r1-hl", "llrrl", [line("Family", "Ratio", "Outcome", "Pseudomedian", "Interval of Walsh averages")],
        "Intervals run from the 26th to the 95th of 120 ordered Walsh averages, an unadjusted 95\\% interval if the differences are independent, continuous, and symmetric. Rows marked a contain eight zero differences; for them the limits only describe the spread.")
    add("False-action share and number of actions in the shared pools.", "tab:e5r1-fa30", "llrrrrr", [line("Family", "Ratio", "FA30, gate", "FA30, ungated", "FA30, matched", "Actions, gate", "Actions, matched")],
        "Actions are means per pool of 400 episodes; the ungated policy has 89.03 at ratio 5 and 93.08 at ratios 10 and 20.")
    add("Relative cost advantage of the gates in the shared pools with simultaneous intervals.", "tab:e5r1-precision", "llrrrr", [line("Family", "Ratio", "Control", "Mean", "Simultaneous 95\\% interval", "One-sided bound")],
        "Positive values favor the gate. The 24 comparisons share one bootstrap maximum over 100{,}000 resamples of the 15 pools.")
    add("Separate Holm adjustment of the 24 tests against the ungated policy.", "tab:e5-ungated-holm24", "llrcrrr", [line("Family", "Outcome", "Ratio", "Direction", "Gate minus control", "Raw $p$", "Holm $p$")],
        "This family was formed after the results were known. The ungated thresholds were chosen with the renewal rule, and the costs follow the mode-aware rule. With thresholds chosen under the mode-aware rule as well, no cost comparison favors a gate (Table~\\ref{s:tab:a1}).")
    add("Cost advantage of the signed top-$k$ gate over the ungated policy for different shares of TWF and OSF, scored with the mode-aware rule.", "tab:e5r1-mode-standardization", "lrrr", [line("Mix of failure modes", "Share", "Ratio 5", "Ratio 10")],
        "Values are relative cost differences; positive values favor the gate. The row with the AI4I labels also changes the weights inside the two groups of failure modes and is therefore not a point on the path of the other rows.")
    add("Variants of the mode-aware rule applied to the selections of the shared pools.", "tab:e5r1-semantics-sensitivity", "p{0.19\\textwidth}p{0.42\\textwidth}ccc", [r"Rule & Meaning & \shortstack{Gate cheaper/\\costlier} & \shortstack{Cost and\\burden met} & \shortstack{All\\criteria} \\"],
        "Counts refer to 24 cost comparisons and 12 combinations of gate family and cost ratio. All criteria add both cost tests with the Holm adjustment over 48 tests.")
    add("Gate configurations that dominate a point of the threshold frontier at all three cost ratios.", "tab:e5r1-frontier-configs", "llll", [line("Family", "Configuration", "Dominating points (5/10/20)", "Nondominated points (5/10/20)")],
        "Counts are out of 61 thresholds. Thresholds of 40 and above give the same outcome and are counted separately.")
    text = "\n".join(e5)
    for a, b in (("Oracle eligibility", "No useless action"), ("Suppress non-target actions without cost (nondeployable upper bound)", "Useless actions are dropped without cost; an upper bound that needs the failure mode"),
                 ("Repeated-waste stress", "Repeated waste"), ("Charge every qualifying non-target action without recomputing predictions", "Every further trigger in an episode that cannot be saved is charged"),
                 ("TWF-only boundary", "Only TWF preventable"), ("Treat OSF as non-target and retain only TWF as preventable", "OSF counts as not preventable"), ("Observed E5", "Simulated"), ("AI4I-label implied", "AI4I labels"),
                 ("Standardized", "Reweighted")):
        text = text.replace(a, b)
    (OUT / "s_e5.tex").write_text(text, encoding="utf-8", newline="\n")
    print("yazildi: s_e5")
    table("s_grid", "Cells of the finite grid in which the strict direction of the cost comparison reverses.", "tab:semantic-grid", "lrrr", [line("Allowed actions", "Cells", "Reversals", "Reversals without repeated labels")],
          [r.replace("All pass", "All").replace("No action", "None").replace("Two-cycle delay", "All, two cycles later").replace("Affectable only", "Only before wear-related failures").replace("Unaffected only", "Only before shocks") for r in old_body("tab:semantic-grid")])
    leg = []
    for caption, label, spec, head, notes in (
        ("False-action shares of the gate and of simple alternatives in the simpler simulator.", "tab:gate-controls", "lcccccc", [line("Cost ratio", "Ungated", "Gate", "Random filter", "Stricter threshold", "Actions, gate", "Break-even")],
         "Shares refer to a lead of more than 30 cycles before the wear limit. The random filter has the action count of the gate. The stricter threshold is half the selected one. Break-even is the cost ratio minus 0.6."),
        ("Effect of the life model and of the gate on cost in the simpler simulator.", "tab:ablation", "lcccccc", [line("Cost ratio", "Saving by life model [\\%]", "$p$", "Extra cost of gate [\\%]", "False actions, ungated", "Gate")],
         "Values are means $\\pm$ population standard deviations over 15 pools; $p$ is a two-sided Wilcoxon value."),
        ("Holm-adjusted Wilcoxon values of further policies against the ungated policy in the simpler simulator.", "tab:holm", "lcccccc", [line("Cost ratio", "Gate", "Reselected threshold", "Raw wear", "Wear and torque", "Fine periodic", "Known wear")],
         "The six columns form one family per cost ratio. The reselected threshold is a stricter rule whose setting was chosen again on validation data; at ratios 2, 10, and 20 it is the same policy as the ungated one, so the value 1.000 compares a policy with itself.")):
        table("tmp", caption, label, spec.replace("lcccccc", "lccccc") if label == "tab:ablation" else spec, head, old_body(label), notes, "scriptsize", sep="4pt")
        leg.append((OUT / "tmp.tex").read_text(encoding="utf-8"))
        (OUT / "tmp.tex").unlink()
    (OUT / "s_legacy.tex").write_text("\n".join(leg), encoding="utf-8", newline="\n")
    print("yazildi: s_legacy")


# ------------------------------------------------------------------ side analyses

def side():
    d = read(A.side, "d1_threshold_metrics.json")
    rows, keys = [], ["0.05", "0.10", "0.20", "0.30", "0.50", "oob"]
    for m in MODES:
        for q, t in (("precision", "Precision"), ("recall", "Recall"), ("f1", "F$_1$")):
            rows.append(line(m if q == "precision" else "", d[m]["positives_test"] if q == "precision" else "", t, *[num(d[m]["mean"][k][q]) for k in keys]))
        if m != MODES[-1]:
            rows.append(r"\addlinespace")
    lo, hi = min(d["TWF"]["oob_threshold"]), max(d["TWF"]["oob_threshold"])
    table("s_thresholds", "Precision and recall of the single-mode random forests at several thresholds.", "s:tab:thresholds", "lrlrrrrrr", [line("Mode", "Positives", "Measure", *keys[:-1], "Out of bag")], rows,
          f"Means over five splits; positives are test records per split. The last column uses the threshold with the highest F$_1$ on the out-of-bag predictions of the training data; for TWF it ranges from {lo:.2f} to {hi:.2f}. All forests equal those of Table~\\ref{{tab:risk}}.", "footnotesize")
    b = read(A.side, "b1_wear_bands.json")
    cal = {"TWF": (2.5666, 4.6), "OSF": (2.2674, 9.8), "HDF": (11.2635, 11.5), "PWF": (8.7966, 9.5), "RNF": (1.1185, 1.9)}
    for m in MODES:
        assert abs(cal[m][0] / cal[m][1] - b["b4_rate_ratios"][m]) < 5e-4
    table("s_rates", "Failure rates per 1{,}000 cycles of the calibration pools and per 1{,}000 rows of AI4I.", "s:tab:rates", "lrrrr", [line("Mode", "Simulated", "AI4I", "Ratio", "Endings")],
          [line(m, num(cal[m][0]), num(cal[m][1], 1), num(b["b4_rate_ratios"][m], 3), b["simulated_first_failures"][m]) for m in MODES],
          "The ratios had to lie between 0.20 and 5.00, a sanity bound and not a calibration target. OSF passes at 0.231 because first-failure stopping removes most high-wear cycles.")
    edge, rows = ["0--50", "50--100", "100--150", "150--200", "200 and more"], []
    for k, e in enumerate(edge):
        x, y = b["ai4i"][k], b["simulated"][k]
        other = lambda q: q["HDF"] + q["PWF"] + q["RNF"]              # noqa: E731
        rows.append(line(e, f"{x['rows']:,}".replace(",", "{,}"), num(100 * x["rows"] / 10000, 1), x["TWF"] + x["OSF"], other(x), f"{y['cycles']:,}".replace(",", "{,}"), num(100 * y["cycles"] / 230656, 1), y["TWF"] + y["OSF"], other(y)))
    table("s_bands", "Failures by tool-wear band in the AI4I records and in the simulated cycles.", "s:tab:bands", "lrrrrrrrr",
          [r" & \multicolumn{4}{c}{AI4I} & \multicolumn{4}{c}{Simulated} \\", r"\cmidrule(lr){2-5}\cmidrule(l){6-9}", line("Wear [min]", "Rows", "Share [\\%]", "TWF, OSF", "Other", "Cycles", "Share [\\%]", "TWF, OSF", "Other")], rows,
          "An AI4I record can carry several labels; a simulated episode ends with one failure.", "footnotesize", sep="4.5pt")
    f = read(A.side, "f3_decomposition.json")["contrasts"]
    rows = []
    for ctrl, t in (("ungated", "Ungated"), ("matched", "Matched")):
        for r in RATIOS:
            for fam in FAM:
                v = f[f"{r}|{fam}|{ctrl}"]
                rows.append(line(t if (r, fam) == (5, FAM[0]) else "", r if fam == FAM[0] else "", NAME[fam], *[num(-1000 * v[k], 2) for k in ("original", "effect_of_restored_failures", "effect_of_returned_cycles", "corrected")], "yes" if v["original"] * v["corrected"] < 0 else ""))
        if ctrl == "ungated":
            rows.append(r"\addlinespace")
    table("s_decomp", "Control minus gate cost under the renewal rule, and the two parts of the change to the mode-aware rule.", "s:tab:decomp", "lrlrrrrc", [line("Control", "Ratio", "Family", "Renewal", "Failures", "Cycles", "Mode-aware", "Reversed")], rows,
          "Cost rates are multiplied by 1{,}000. The columns Failures and Cycles give the change caused by the added failures and the added operating cycles, in this order. Settings are those selected with the renewal rule.", "footnotesize", sep="4.5pt")
    a, rows = read(A.side, "a1_selection_replay.json")["cells"], []

    def span(v):
        return str(min(v)) if min(v) == max(v) else f"{min(v)}--{max(v)}"
    for r in RATIOS:
        for fam in FAM:
            o, c = a[f"original|{r}|{fam}"], a[f"corrected|{r}|{fam}"]
            rows.append(line(r if fam == FAM[0] else "", NAME[fam], span(o["h"]), span(o["ungated_h"]), num(-o["difference_percent"], 2, True), span(c["h"]), span(c["ungated_h"]), num(-c["difference_percent"], 2, True)))
        if r != 20:
            rows.append(r"\addlinespace")
    table("s_a1", "Settings and gate costs after selection with the renewal rule and with the mode-aware rule.", "s:tab:a1", "rlcccccc",
          [r" & & \multicolumn{3}{c}{Selected with the renewal rule} & \multicolumn{3}{c}{Selected with the mode-aware rule} \\", r"\cmidrule(lr){3-5}\cmidrule(l){6-8}", line("Ratio", "Family", "$h$, gate", "$h$, ungated", "Difference [\\%]", "$h$, gate", "$h$, ungated", "Difference [\\%]")], rows,
          "Selections on the five validation pools; costs on the 15 shared evaluation pools, always under the mode-aware rule. The difference is ungated minus gate cost in percent of the ungated cost; positive values favor the gate. Ranges show the five selections.", "footnotesize", sep="4.5pt")
    i, share, rows = read(A.side, "i1_denominators.json"), read(A.side, "i1_variance_share.json")["share_of_sum_of_squares"], []
    who = {"counter": "Counterfactual query", "risk": "Component risk", "action": "Action value"}
    for s in "ABCD":
        for k in ("counter", "risk", "action"):
            v, w = i["contrasts"][f"{s}:{k}"], share[f"{s}:{k}"]
            rows.append(line(s if k == "counter" else "", who[k], w["zero_differences"], num(100 * w["largest"], 1), f"{v['full_sample_se']:.3g}", f"{v['smallest_above_rounding']:.2g}", num(100 * v["ratio_smallest_above_rounding_to_full"], 2), f"{v['replicates_below_5_percent']:,}".replace(",", "{,}"),
                             v["replicates_at_rounding_level"]))
    table("s_den", "Paired differences and resampled standard errors of the 12 planned comparisons of the multi-component repair experiment.", "s:tab:den", "llrrrrrrr",
          [r"System & Comparator & \shortstack{Zero\\differences} & \shortstack{Largest\\share [\%]} & \shortstack{Standard\\error} & \shortstack{Smallest\\resampled} & \shortstack{In \% of\\full} & \shortstack{Resamples\\below 5\%} & \shortstack{Rounding\\level} \\"], rows,
          "Zero differences are out of 100 episodes. Largest share is the part of the sum of squares carried by one episode. The smallest resampled standard error excludes rounding residues below $10^{-9}$, which the last column counts. Resamples are out of 100{,}000.", "scriptsize", sep="3.6pt")
    # main table: how far the error reached
    old = {}
    for row in csv.DictReader(open(EXP / "tool_shared_pools/processed/family_evaluation_rows.csv", encoding="utf-8")):
        if row["ratio"] != "2":
            old.setdefault((int(row["ratio"]), row["family"]), []).append((float(row["gate_cost_rate"]), float(row["ungated_cost_rate"]), float(row["matched_cost_rate"])))
    cor = {}
    for row in csv.DictReader(open(EXP / "tool_shared_pools_rescored/processed/mechanism_corrected_evaluation_rows.csv", encoding="utf-8")):
        if row["ratio"] != "2":
            cor.setdefault((int(row["ratio"]), row["family"]), []).append((float(row["gate_cost_rate"]), float(row["ungated_cost_rate"]), float(row["matched_cost_rate"])))
    diff = lambda v, k: 100 * (np.mean([x[0] for x in v]) / np.mean([x[k] for x in v]) - 1)   # noqa: E731
    cells = {}

    def reach(r, fam):
        c = a[f"corrected|{r}|{fam}"]
        x = (diff(old[(r, fam)], 1), diff(old[(r, fam)], 2), diff(cor[(r, fam)], 1), diff(cor[(r, fam)], 2), c["difference_percent"])
        assert abs(x[2] - a[f"original|{r}|{fam}"]["difference_percent"]) < 1e-9
        cells[(r, fam)] = x
        return [num(-v, 2, True) for v in x]                          # shown as control minus gate, like every other table of the article
    table("m_reach", "Cost advantage of the gates in the shared pools under the renewal rule and in two steps of the change to the mode-aware rule.", "tab:reach", "clccccc",
          [r" & & \multicolumn{2}{c}{Renewal rule} & \multicolumn{2}{c}{Mode-aware scores} & Mode-aware scores \\", r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}", r" & & & & & & and selection \\", r"\cmidrule(l){7-7}",
           line("Ratio", "Gate family", "Ungated", "Evaluation-matched", "Ungated", "Evaluation-matched", "Ungated")], by_ratio(reach),
          "Entries are control minus gate cost in percent of the control cost, both averaged over 15 evaluation pools, so positive values favor the gate. Settings come from five validation pools. The evaluation-matched threshold uses the evaluation data, so its columns are descriptive only.",
          star=True, place="t", full=True)
    (OUT / "m_reach.json").write_text(json.dumps({f"{k[0]}|{k[1]}": v for k, v in cells.items()}, indent=1), encoding="utf-8")


# ------------------------------------------------------------------ nested replicates

def nested():
    prim, sec, arms = read(A.nested, "primary.json"), read(A.nested, "secondary.json"), read(A.nested, "arms.json")

    def h(v):
        m = v["h_median"]
        return f"{m:.0f}" if m == int(m) else f"{m:.1f}"

    def pair(r, arm, f):
        v = arms[f"{r}|{arm}|{f}"]
        return h(v), num(v["actions"], 1)
    rows = by_ratio(lambda r, f: [*pair(r, "gate", f), *pair(r, "matched", f), *pair(r, "wear", f), *pair(r, "permuted", f), *pair(r, "ungated", "-"), pv(prim["cells"][f"{r}|{f}"]["p_holm"])])
    table("m_arms", "Selected thresholds, actions per 400 episodes, and adjusted $p$-values of the confirmatory comparison.", "tab:arms", "clrrrrrrrrrrr",
          [r" & & \multicolumn{2}{c}{Gate} & \multicolumn{2}{c}{Matched} & \multicolumn{2}{c}{Wear gate} & \multicolumn{2}{c}{Shuffled} & \multicolumn{2}{c}{Ungated} & \\",
           r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}\cmidrule(lr){11-12}", line("Ratio", "Gate family", *["$h$", "Actions"] * 5, "Holm $p$")], rows,
          "Medians of the threshold $h$ and mean numbers of actions over 200 replicates. The $p$-value tests whether the gate is cheaper than both the matched threshold and the wear gate.", star=True, place="t", full=True)
    table("s_v1primary", "Comparison under the mode-aware plan, selected and scored with the mode-aware rule.", "s:tab:v1primary", "rlrllrr",
          [line("Ratio", "Family", "Gate cost", "Matched minus gate [\\%]", "Wear gate minus gate [\\%]", "$p$", "Holm $p$")],
          by_ratio(lambda r, f: [num(prim["cells"][f"{r}|{f}"]["gate_rate"], 5), ci(prim["cells"][f"{r}|{f}"]["matched"]), ci(prim["cells"][f"{r}|{f}"]["raw_wear"]), pv(prim["cells"][f"{r}|{f}"]["p_cell"]), pv(prim["cells"][f"{r}|{f}"]["p_holm"])]),
          "Positive differences favor the gate. Intervals are 95\\% percentile bootstrap intervals over 200 replicates. $p$ is the larger of the two one-sided sign-flip values.", "scriptsize", sep="4pt")
    table("s_effect", "Standardized paired effects and spread of the confirmatory comparison.", "s:tab:effect", "rllrlr",
          [line("Ratio", "Family", "Effect, matched", "SD [\\%]", "Effect, wear gate", "SD [\\%]")],
          by_ratio(lambda r, f: [x for c in ("matched", "raw_wear") for x in (f"{num(prim['cells'][f'{r}|{f}'][c]['dz'])} [{num(prim['cells'][f'{r}|{f}'][c]['dz_ci'][0])}, {num(prim['cells'][f'{r}|{f}'][c]['dz_ci'][1])}]", num(prim["cells"][f"{r}|{f}"][c]["sd_percent"]))]),
          "The effect is the mean paired difference divided by its standard deviation over replicates; positive values favor the gate.", "footnotesize")
    table("s_secondary", "Cost differences between the gate and the other controls.", "s:tab:secondary", "rllll", [line("Ratio", "Family", "Shuffled minus gate [\\%]", "Ungated minus gate [\\%]", "Fine threshold minus gate [\\%]")],
          by_ratio(lambda r, f: [ci(sec[f"{r}|{f}"][c]) for c in ("permuted", "ungated", "fine")]), "Positive values favor the gate. Intervals as in Table~\\ref{s:tab:primary}; no test is attached.", "scriptsize", sep="4pt")
    rows = []
    for r in RATIOS:
        for arm, t in (("gate", "Gate"), ("matched", "Matched"), ("wear", "Wear gate"), ("permuted", "Shuffled")):
            for f in FAM:
                v = arms[f"{r}|{arm}|{f}"]
                rows.append(line(r if (arm, f) == ("gate", FAM[0]) else "", t if f == FAM[0] else "", NAME[f], f"{h(v)} ({v['h_min']}--{v['h_max']})", num(v["rate"], 4), num(v["actions"], 1), num(v["failures"], 1), num(v["availability"], 4), num(1000 * v["b15"], 2), num(100 * v["fa30"], 1)))
        for arm, t in (("ungated", "Ungated"), ("fine", "Fine threshold")):
            v = arms[f"{r}|{arm}|-"]
            rows.append(line("", t, "", f"{h(v)} ({v['h_min']}--{v['h_max']})", num(v["rate"], 4), num(v["actions"], 1), num(v["failures"], 1), num(v["availability"], 4), num(1000 * v["b15"], 2), num(100 * v["fa30"], 1)))
        if r != 20:
            rows.append(r"\addlinespace")
    head = [line("Ratio", "Policy", "Family", "$h$, median (range)", "Cost rate", "Actions", "Failures", "Availability", "1{,}000 $B_{15}$", "FA30 [\\%]")]
    body = "\n".join(["\\begin{scriptsize}", "\\setlength{\\tabcolsep}{3.2pt}", "\\begin{longtable}{@{}rllrrrrrrr@{}}", "\\caption{Settings and outcomes of every policy, means over 200 replicates.}\\label{s:tab:arms}\\\\", "\\toprule", *head, "\\midrule", "\\endfirsthead",
                      "\\toprule", *head, "\\midrule", "\\endhead", "\\bottomrule", "\\endfoot", *rows, "\\end{longtable}", "\\end{scriptsize}"])
    (OUT / "s_arms.tex").write_text(body + "\n", encoding="utf-8", newline="\n")
    print("yazildi: s_arms")
    table("s_modes", "Mean number of actions per failure mode that ends the episode, at a cost ratio of 10.", "s:tab:modes", "llrrrrr", [line("Policy", "Family", *MODES)],
          [line(t if f == FAM[0] else "", NAME[f], *[num(arms[f"10|{arm}|{f}"]["actions_by_mode"][m], 1) for m in MODES]) for arm, t in (("gate", "Gate"), ("matched", "Matched"), ("wear", "Wear gate"), ("permuted", "Shuffled")) for f in FAM]
          + [line("Ungated", "", *[num(arms["10|ungated|-"]["actions_by_mode"][m], 1) for m in MODES])], "Under the mode-aware rule only actions before TWF and OSF prevent a failure.", "footnotesize")
    q = read(A.nested, "quality.json")
    table("s_quality", "Closeness of the matched threshold and difference between the gate and the shuffled gate.", "s:tab:quality", "rlrrrrrr",
          [r" & & \multicolumn{2}{c}{Gap, validation} & \multicolumn{2}{c}{Gap, evaluation} & \shortstack{Cost above fine\\threshold [\%]} & \shortstack{Other action,\\shuffled [\%]} \\", r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}", line("Ratio", "Family", "Mean", "Absolute", "Mean", "Absolute", "", "")],
          by_ratio(lambda r, f: [num(q["matched"][f"{r}|{f}"][k], 2) for k in ("validation_gap_mean", "validation_gap_abs_mean", "evaluation_gap_mean", "evaluation_gap_abs_mean", "penalty_against_fine_percent")] + [num(100 * q["permuted_differs_from_gate"][f"{r}|{f}"], 1)]),
          "Gaps are actions of the matched threshold minus actions of the gate. The last column is the share of episodes in which the shuffled gate acts at another cycle than the gate.", "footnotesize", sep="4.5pt")
    ds, rows = q["distinct_policies"], []
    for k, t in (("ungated", "Ungated"), ("fine", "Fine threshold")):
        rows.append(line(t, "", {"ungated": 10, "fine": 62}[k], num(ds[k]["mean"], 1), f"{ds[k]['min']}--{ds[k]['max']}"))
    for k, t in (("gate", "Gate"), ("permuted", "Shuffled"), ("wear", "Wear gate")):
        for j, f in enumerate(FAM):
            rows.append(line(t if j == 0 else "", NAME[f], [10, 60, 90, 150][j], num(ds[k]["mean"][j], 1), f"{ds[k]['min'][j]}--{ds[k]['max'][j]}"))
    table("s_distinct", "Number of different policies in every search grid on the validation pool.", "s:tab:distinct", "llrrr", [line("Policy", "Family", "Candidates", "Mean", "Range")], rows,
          "Two candidates count as one policy if they act at the same cycles in all 300 validation episodes.", "footnotesize")
    pr, rows = read(A.nested, "propagation.json"), []
    for r in RATIOS:
        v = pr[f"{r}|ungated"]
        rows.append(line(r, "Ungated", num(v["h_original"], 1), num(v["h_corrected"], 1), num(v["actions_original"], 1), num(v["actions_corrected"], 1), num(v["cost_of_original_selection"]["percent"], 2), "", ""))
        for f in FAM:
            v = pr[f"{r}|{f}"]
            rows.append(line("", NAME[f], num(v["h_original"], 1), num(v["h_corrected"], 1), num(v["actions_original"], 1), num(v["actions_corrected"], 1), num(v["cost_of_original_selection"]["percent"], 2), num(v["gate_against_ungated_original"]["percent"], 2, True),
                             num(v["gate_against_ungated_corrected"]["percent"], 2, True)))
        if r != 20:
            rows.append(r"\addlinespace")
    table("s_propagation", "Selection with either rule in the 200 replicates of the mode-aware plan, scored with the mode-aware rule.", "s:tab:propagation", "rlrrrrrrr",
          [r" & & \multicolumn{2}{c}{Mean $h$} & \multicolumn{2}{c}{Actions} & \shortstack{Saving by new\\selection [\%]} & \multicolumn{2}{c}{Ungated minus gate [\%]} \\", r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){8-9}", line("Ratio", "Policy", "Renewal", "Mode-aware", "Renewal", "Mode-aware", "", "Renewal", "Mode-aware")],
          rows, "Costs are always scored with the mode-aware rule on the evaluation pools; the saving is given in percent of the cost of the selection with the renewal rule. The two last columns compare gate and ungated policy when both were selected with the same rule; positive values favor the gate. Secondary selection keys are those of the shared pools.", "footnotesize", sep="3.2pt")
    b, rows = read(A.nested, "burden.json"), []
    for den, t in (("own_cycles", "Cycles of the policy"), ("common_cycles", "Cycles without actions"), ("per_action", "Number of actions")):
        for only, t2 in (("all", "All"), ("affectable", "TWF, OSF")):
            rows.append(line(t if only == "all" else "", t2, *[b[f"{c}|B{x}|{den}|{only}"] for c in ("matched", "raw_wear") for x in (5, 10, 15, 20, 30)]))
    rows.append(r"\addlinespace")
    table("s_burden", "Number of the 12 combinations in which the gate has the larger early-action burden.", "s:tab:burden", "llrrrrrrrrrr",
          [r" & & \multicolumn{5}{c}{Against matched threshold} & \multicolumn{5}{c}{Against wear gate} \\", r"\cmidrule(lr){3-7}\cmidrule(l){8-12}", line("Burden divided by", "Endings", *["5", "10", "15", "20", "30"] * 2)], rows[:-1],
          "Column heads give the cutoff in cycles. For false actions with cutoffs of 10, 20, 30, and 40 cycles the gate has the larger share in " + ", ".join(str(b[f"matched|FA{y}"]) for y in (10, 20, 30, 40)) + " combinations against the matched threshold and in "
          + ", ".join(str(b[f"raw_wear|FA{y}"]) for y in (10, 20, 30, 40)) + " against the wear gate.", "footnotesize", sep="4pt")
    comp, rows = read(A.nested, "composition.json"), []
    for ctrl, t in (("matched", "Matched"), ("raw_wear", "Wear gate"), ("ungated", "Ungated")):
        for r in RATIOS:
            for f in FAM:
                z = comp["break_even"][f"{r}|{f}|{ctrl}"]["sign_changes_at"]
                rows.append(line(t if (r, f) == (5, FAM[0]) else "", r if f == FAM[0] else "", NAME[f], num(sec[f"{r}|{f}"][ctrl]["percent"], 2, True), *[num(comp[s][f"{r}|{f}"][ctrl]["percent"], 2, True) for s in ("0.35", "0.386", "0.5")], ", ".join(num(100 * x, 0) for x in z) or "none"))
        if ctrl != "ungated":
            rows.append(r"\addlinespace")
    table("s_composition", "Cost advantage of the gate for other shares of TWF and OSF endings, with fixed policies.", "s:tab:composition", "lrlrrrrr", [line("Control", "Ratio", "Family", f"{100 * comp['observed_share']:.1f}\\%", "35\\%", "38.6\\%", "50\\%", "Sign change at [\\%]")], rows,
          "Control minus gate cost in percent of the control cost; positive values favor the gate. The first share is the simulated one. The last column gives the shares between 2\\% and 98\\% at which the mean difference changes its sign.", "scriptsize", sep="4pt", place="p")
    pop, near, rows = read(A.nested, "populations.json"), read(A.extra, "stored.json"), []
    for s, t in (("0", "Simulated mix"), ("1", "Scenario 1"), ("2", "Scenario 2")):
        if s in pop:
            v = pop[s]
            rows.append(line(t, v["replicates"], num(100 * v["share"], 1), num(v["mean_life"], 1), num(v["wear_mean"], 1), num(v["wear_ks"], 3), f"{num(v['rul_rmse'][0])} $\\pm$ {num(v['rul_rmse'][1])}", num(near[s]["n4_40"]["rmse"]), *[num(100 * v["pass_rate"][f], 0) for f in FAM]))
    table("s_populations", "Evaluation pools of the simulated mix and of the two scenarios.", "s:tab:populations", "lrrrrrrrrrrr",
          [r" & & & & \multicolumn{2}{c}{Tool wear} & \multicolumn{2}{c}{Life error} & \multicolumn{4}{c}{Open gates [\%]} \\", r"\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(l){9-12}", line("Mix", "Replicates", "Share [\\%]", "Life", "Mean", "KS", "RMSE", "Decisions", "Absolute", "Top-$k$", "Share", "Reset")], rows,
          "Share, share of TWF and OSF endings; life, mean cycles to the first failure; KS, distance of tool wear to AI4I, whose mean is 107.95~min; RMSE, error of the tool-life model on separate pools $\\pm$ standard deviation over replicates; decisions, the same error at cycles with a predicted life of at most 40 in episodes that end by TWF or OSF; open gates, share of candidate cycles at which the gate is open, averaged over configurations.", "footnotesize", sep="3.6pt")
    for s, t in (("1", "38.6\\%"), ("2", "50\\%")):
        if (Path(A.nested) / f"scenario_{s}.json").is_file():
            c = read(A.nested, f"scenario_{s}.json")["contrasts"]
            table(f"s_scenario{s}", f"Cost differences in the scenario with a target of {t} TWF and OSF endings (30 replicates).", f"s:tab:scenario{s}", "rlllll", [line("Ratio", "Family", "Matched [\\%]", "Wear gate [\\%]", "Shuffled [\\%]", "Ungated [\\%]")],
                  by_ratio(lambda r, f: [ci(c[f"{r}|{f}"][k]) for k in ("matched", "raw_wear", "permuted", "ungated")]), "Control minus gate cost in percent of the control cost; positive values favor the gate. Training, selection, and evaluation were repeated in the scenario.", "scriptsize", sep="3.2pt")
    p, rows = read(A.nested, "prevention.json"), []
    for k, v in p.items():
        a_, b_, c_, kind = k.split("|")
        if kind == "frozen":
            w = p[f"{a_}|{b_}|{c_}|reselected"]
            rng = lambda u, ctrl: f"{num(min(x[ctrl]['percent'] for x in u['contrasts'].values()), 2)} to {num(max(x[ctrl]['percent'] for x in u['contrasts'].values()), 2)}"   # noqa: E731
            rows.append(line(num(float(a_), 2), num(float(b_), 2), c_, v["gate_cheaper_than_both"], v["gate_cheaper_than_ungated"], w["gate_cheaper_than_both"], w["intervals_above_zero_for_both"], w["gate_cheaper_than_ungated"], rng(w, "matched"), rng(w, "raw_wear")))
    table("s_prevention", "Gate against controls under 11 prevention assumptions.", "s:tab:prevention", "rrrrrrrrll",
          [r"\multicolumn{3}{c}{Assumption} & \multicolumn{2}{c}{Same policies} & \multicolumn{5}{c}{Policies selected again} \\", r"\cmidrule(lr){1-3}\cmidrule(lr){4-5}\cmidrule(l){6-10}",
           line("TWF, OSF", "Other", "Lead", "Both", "Ungated", "Both", "Clear", "Ungated", "Matched [\\%]", "Wear gate [\\%]")], rows,
          "The first two columns are prevention probabilities; lead is the minimum lead in cycles. Both, combinations (of 12) in which the gate is cheaper on average than the matched threshold and the wear gate; clear, both 95\\% intervals above zero; ungated, cheaper than the ungated policy. The last columns give the range of the mean differences over the 12 combinations; positive values favor the gate.", "scriptsize", sep="3.6pt")
    hs = read(A.nested, "practical.json")
    table("s_practical", "Size of the differences per 1{,}000 operating cycles.", "s:tab:practical", "rlrrrrrr",
          [r" & & \multicolumn{3}{c}{Against matched threshold} & \multicolumn{3}{c}{Against ungated policy} \\", r"\cmidrule(lr){3-5}\cmidrule(l){6-8}", line("Ratio", "Family", *["Cost", "Failures", "Actions"] * 2)],
          by_ratio(lambda r, f: [num(hs[f"{r}|{f}"][c][k], 3) for c in ("matched", "ungated") for k in ("cost_in_corrective_actions", "failures_avoided_by_gate", "actions_saved_by_gate")]),
          "Cost, cost saved by the gate in units of one corrective repair; failures, failures avoided by the gate; actions, replacements saved by the gate. Negative values are losses.", "footnotesize", sep="4.5pt")


# ------------------------------------------------------------------ seeded faults

def faults():
    d = read(A.faults, "summary.json")
    rows = []
    for t in d["total"]:
        assert t["generated"] == t["mutants"], "sampling was used"
        rows.append(line(SYSTEM[t["system"]], t["mutants"], t["crash"] + t["timeout"], t["unresolved"], t["irrelevant"], t["relevant"], t["p1"], t["p2"], t["p3"], t["p2_not_p1"], t["alarm_p1"], t["alarm_p2"]))
        if t["system"] == "S2":
            rows.append(r"\addlinespace")
    add = lambda k: sum(t[k] for t in d["total"])      # noqa: E731
    rows += [r"\midrule", line("All systems", add("mutants"), add("crash") + add("timeout"), *[add(k) for k in ("unresolved", "irrelevant", "relevant", "p1", "p2", "p3", "p2_not_p1", "alarm_p1", "alarm_p2")])]
    table("m_faults", "Seeded faults and correct evaluators in the five systems.", "tab:faults", "lrrrrrrrrrrr",
          [r" & \multicolumn{5}{c}{Faults} & \multicolumn{4}{c}{Relevant faults found by} & \multicolumn{2}{c}{False alarms} \\", r"\cmidrule(lr){2-6}\cmidrule(lr){7-10}\cmidrule(l){11-12}",
           line("System", "All", "Crash", "Unresolved", "Minor", "Relevant", "Tests", "Checks", "Either", "Only checks", "Tests", "Checks")], rows,
          "The first two systems resemble the two experiments of the article. Unresolved faults agree with the correct program on 10{,}000 random inputs, and minor faults change fewer than 10 of 200 study decisions. Both procedures had the same number of runs, and false alarms are counted on 40 correct evaluators per system.", star=True, place="t", full=True, size="small", sep="4pt")
    rows = []
    for r in d["table"]:
        rows.append(line(SYSTEM[r["system"]] if r["stage"] == "account" else "", STAGE[r["stage"]], r["mutants"], r["crash"] + r["timeout"], r["unresolved"], r["irrelevant"], r["relevant"], r["p1"], r["p2"], r["p2_not_p1"], r["p1_not_p2"], r["alarm_p1"], r["alarm_p2"], r["executions"]))
        if r["stage"] == "infer" and r["system"] != "S5":
            rows.append(r"\addlinespace")
    table("s_faults", "Seeded faults by system and part of the evaluator.", "s:tab:faults", "llrrrrrrrrrrrr",
          [r" & & \multicolumn{5}{c}{Faults} & \multicolumn{4}{c}{Relevant faults found by} & \multicolumn{2}{c}{False alarms} & \\", r"\cmidrule(lr){3-7}\cmidrule(lr){8-11}\cmidrule(lr){12-13}",
           line("System", "Part", "All", "Crash", "Unres.", "Minor", "Rel.", "Tests", "Checks", "Only ch.", "Only te.", "Tests", "Checks", "Runs")], rows,
          "Rel., relevant faults; only ch. and only te., found by the checks or the tests alone; runs, test runs of each procedure per evaluator. Unres., agrees with the correct program on 10{,}000 random inputs. False alarms are out of 40 correct evaluators. Age replacement has no shuffled control.", "scriptsize", sep="2.6pt")
    s, rows = read(A.faults, "set_d.json"), []
    for x in s:
        state = {"setting": "setting", "relevant": f"{x.get('changed_studies')}", "irrelevant": f"{x.get('changed_studies')}", "unresolved": "0", "crash": "crash"}[x["status"]]
        rows.append(line(x["number"], x["class"] if x["number"] in (1, 7, 13, 19) else "", x["fault"].replace("R2", "$R^2$").replace("5%", "5\\%"), state, "yes" if x.get("p1") else "no", "yes" if x.get("p2") else "no", "yes" if x.get("warnings") else ""))
        if x["number"] in (6, 12, 18):
            rows.append(r"\addlinespace")
    table("s_setd", "Twenty-four typical faults of maintenance evaluators, as an illustration.", "s:tab:setd", "rllrccc", [line("No.", "Part", "Fault", "Changed studies", "Tests", "Checks", "Warning")], rows,
          "Changed studies are out of 200; faults marked setting change a threshold or the data and leave the code correct. Warnings of the checks are shown but not counted as findings. The faults 7, 13, 14, and 19 occurred in the multi-component repair experiment. Fault 1 turns the mode-aware rule into the renewal rule, which is valid; it counts here as a deviation from the specification of that program.", "footnotesize", sep="4pt")


# ------------------------------------------------------------------ analyses added after the main results

XFAM = ["abs_top2", "signed_top", "signed_share", "wear_reset"]       # family names of the added analyses, in the order of FAM
MIX = (("0", "Simulated"), ("1", "Scenario 1"), ("2", "Scenario 2"))


def ci2(v, d=2):
    return f"{num(v['mean'], d)} [{num(v['ci'][0], d)}, {num(v['ci'][1], d)}]"


def extra():
    x, sec, prim = read(A.extra, "stored.json"), read(A.nested, "secondary.json"), read(A.nested, "primary.json")["cells"]
    rows = []
    for s, t in MIX:
        for r in RATIOS:
            n = x[s][str(r)]["n1"]
            rows.append(line(t if r == 5 else "", r, *[ci2(n[k]["vs_ungated"]) for k in ("veto", "latest", "perfect")], ci2(n["veto"]["vs_wear60"])))
        if s != "2":
            rows.append(r"\addlinespace")
    table("s_ceiling", "Cost saved by policies that know more than a gate can know.", "s:tab:ceiling", "lrllll",
          [r" & & \multicolumn{3}{c}{Saving against the ungated policy [\%]} & \shortstack{Against wear\\gate [\%]} \\", r"\cmidrule(lr){3-5}\cmidrule(l){6-6}", line("Mix", "Ratio", "Knows the mode", "Mode and last trigger", "Perfect timing", "Knows the mode")], rows,
          "Positive values are savings, with 95\\% intervals over 200 replicates for the simulated mix and 30 for each scenario. The wear gate has 60 candidates.", "scriptsize", sep="4pt")
    rows = []
    for r in RATIOS:
        for k, t in (("wear_limit", "Wear limit"), ("wear_limit_by_type", "Wear limit per type"), ("age_limit", "Age limit")):
            v = x["0"][str(r)]["n2"][k]
            lim = v["median_limit"]
            g = [v["gates_vs_it"][f]["mean"] for f in XFAM]
            rows.append(line(r if k == "wear_limit" else "", t, " / ".join(num(q, 0) for q in lim) if isinstance(lim, list) else num(lim, 0), ci2(v["vs_ungated"]), ci2(v["vs_wear60"]), f"{num(min(g))} to {num(max(g))}"))
        if r != 20:
            rows.append(r"\addlinespace")
    table("s_rules", "Classical rules without a learned model in the 200 replicates.", "s:tab:rules", "rlllll",
          [line("Ratio", "Rule", "Median limit", "Saving against ungated [\\%]", "Against wear gate [\\%]", "Rule minus gates [\\%]")], rows,
          "Limits are minutes of tool wear, for types L, M, and H where three values are given, or cycles for the age limit. Positive savings favor the rule. The last column is the cost of the rule minus that of a gate in percent of the rule, from the lowest to the highest of the four families; negative values mean that the rule is cheaper.", "scriptsize", sep="4pt")
    rows = []
    for r in RATIOS:
        for f, g in zip(FAM, XFAM):
            v = x["0"][str(r)]["n3"][g]
            d = v["distinct"]
            rows.append(line(r if f == FAM[0] else "", NAME[f], *[num(d[k], 1) for k in ("n_gate", "n_wear", "n_ungated")], num(prim[f"{r}|{f}"]["raw_wear"]["percent"]), ci2(v["wear_minus_gate"]), num(sec[f"{r}|{f}"]["ungated"]["percent"]), ci2(v["ungated_minus_gate"])))
        if r != 20:
            rows.append(r"\addlinespace")
    table("s_equal", "Cost differences when both sides search the same number of different policies.", "s:tab:equal", "rlrrrrlrl",
          [r" & & \multicolumn{3}{c}{Different policies} & \multicolumn{2}{c}{Wear gate minus gate [\%]} & \multicolumn{2}{c}{Ungated minus gate [\%]} \\", r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(l){8-9}",
           line("Ratio", "Family", "Gate", "Wear gate", "Ungated", "Full", "Equal search", "Full", "Equal search")], rows,
          "In the equal search the larger side is reduced to the number of different policies of the smaller one, 200 times at random in every replicate, and the costs are averaged. Negative values mean that the gate is costlier.", "scriptsize", sep="3.4pt")
    rows = by_ratio(lambda r, f: [ci(sec[f"{r}|{f}"]["permuted"])] + [ci2(x["0"][str(r)]["n6"][XFAM[FAM.index(f)]][k]) for k in ("cycle_same_setting", "episode_same_setting", "episode_selected")])
    table("s_shuffle", "Cost of shuffled gates minus cost of the gates for two kinds of shuffling.", "s:tab:shuffle", "rlllll",
          [r" & & \multicolumn{2}{c}{Decisions moved between cycles [\%]} & \multicolumn{2}{c}{Decisions taken from another machine [\%]} \\", r"\cmidrule(lr){3-4}\cmidrule(l){5-6}", line("Ratio", "Family", "Selected again", "Same setting", "Same setting", "Selected again")], rows,
          "Differences in percent of the shuffled gate; positive values favor the real gate. In the right half an episode receives the sequence of gate decisions of another episode of the same machine type.", "scriptsize", sep="3.6pt")
    rows = by_ratio(lambda r, f: [ci2(x["0"][str(r)]["n5"][XFAM[FAM.index(f)]][k]) for k in ("matched", "wear", "ungated")])
    table("s_fivemode", "Cost differences when all five failure modes have the shares of the AI4I labels.", "s:tab:fivemode", "rllll",
          [line("Ratio", "Family", "Matched [\\%]", "Wear gate [\\%]", "Ungated [\\%]")], rows,
          "Control minus gate cost in percent of the control cost, with fixed policies and reweighted episodes; positive values favor the gate. The shares of TWF, OSF, HDF, PWF, and RNF are 12.3\\%, 26.3\\%, 30.8\\%, 25.5\\%, and 5.1\\% of 373 labels.", "scriptsize", sep="4pt")
    t, rows = read(A.extra, "tuning.json"), []
    for c in [f"{q / 10:.1f}" for q in range(1, 10)]:
        rows.append(line(c, *[num(t["forests"][k]["v1_setting"]["thresholds"][c][m], 2) for k in ("any", "wear") for m in ("precision", "recall", "f1")]))
    a, w = t["forests"]["any"], t["forests"]["wear"]
    table("s_gateforests", "Precision, recall, and F$_1$ of forests with the settings of the gates on held-out records.", "s:tab:gateforests", "lrrrrrr",
          [r" & \multicolumn{3}{c}{Any failure} & \multicolumn{3}{c}{TWF or OSF} \\", r"\cmidrule(lr){2-4}\cmidrule(l){5-7}", line("Probability", "Precision", "Recall", "F$_1$", "Precision", "Recall", "F$_1$")], rows,
          f"Means over five stratified splits with 20\\% held-out records, 100 trees, a minimum leaf size of 2, and balanced class weights. Average precision is {num(a['v1_setting']['ap'])} and {num(w['v1_setting']['ap'])}; with tuned settings it is {num(a['chosen_ap'])} and {num(w['chosen_ap'])}.", "footnotesize")


SYSTEM2 = {"S6": "Cold standby", "S7": "Imperfect repair", "S8": "Group replacement"}
SETS = (("any_v1", "Any failure, standard"), ("any_tuned", "Any failure, tuned"), ("wear_labels", "TWF or OSF"), ("cause_forecast", "Forecast of the cause"))
FAMS5 = (("abs_top2", "Absolute top-2"), ("signed_top", "Signed top-$k$"), ("signed_share", "Signed share"), ("wear_reset", "Wear reset"), ("direct", "No explanation"))


def loop():
    """Closed loop without a prevention rule (N9)."""
    d = read(A.extra, "closed_loop.json")
    for v, name, title in (("new_tool", "s_loopa", "a new tool after every failure"), ("tool_stays", "s_loopb", "the tool kept after HDF, PWF, and RNF")):
        c = d[v]["contrasts"]
        table(name, f"Cost differences in the simulation without a prevention rule, with {title}.", f"s:tab:{name[2:]}", "rlllll", [line("Ratio", "Family", "Matched [\\%]", "Wear gate [\\%]", "Ungated [\\%]", "Wear limit per type [\\%]")],
              by_ratio(lambda r, f: [ci2(c[f"{r}|{XFAM[FAM.index(f)]}"][k]) for k in ("matched", "wear", "ungated", "wear_limit_by_type")]),
              f"Control minus gate cost in percent of the control cost over {d['replicates']} replicates with 40 machines and 500 cycles each; positive values favor the gate.", "scriptsize", sep="3.4pt")
    rows, a, b = [], d["new_tool"]["cost"], d["tool_stays"]["cost"]
    for r in RATIOS:
        for i, (k, t) in enumerate((("ungated|-1", "Ungated"), ("ungated_origsel|-1", "Ungated, chosen with the original rule"), ("gate|1", "Signed top-$k$ gate"), ("wear|1", "Wear gate"))):
            v = a[f"{r}|{k}"]
            rows.append(line(r if i == 0 else "", t, *[num(1000 * v[q], 1) for q in ("closed_loop", "corrected", "original")], num(100 * (v["corrected"] / v["closed_loop"] - 1), 2, True), num(100 * (v["original"] / v["closed_loop"] - 1), 1, True), num(1000 * b[f"{r}|{k}"]["closed_loop"], 1)))
        if r != 20:
            rows.append(r"\addlinespace")
    table("s_loopcost", "Cost per 1{,}000 cycles in the simulation and under the two accounting rules.", "s:tab:loopcost", "rlrrrrrr",
          [r" & & \multicolumn{3}{c}{Cost, new tool after every failure} & \multicolumn{2}{c}{Rule minus simulation [\%]} & \\", r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}", line("Ratio", "Policy", "Simulation", "Corrected", "Original", "Corrected", "Original", "Tool kept")], rows,
          "The rules are applied to the stored evaluation pools of the same replicates and weighted to the machine types of the simulation. The last column is the cost in the version that keeps the tool after HDF, PWF, and RNF.", "footnotesize", sep="4pt")


def better():
    """Gates with better models (N10)."""
    d, rows = read(A.extra, "improved.json"), []
    c = d["cells"]
    for i, (s, t) in enumerate(SETS):
        for j, (f, u) in enumerate(FAMS5):
            cells = []
            for ctrl in ("matched", "wear"):
                for r in RATIOS:
                    v = c[f"{r}|{s}|{f}"][ctrl]
                    cells.append(num(v["mean"], 2, True) + ("$^{\\mathrm{a}}$" if v["ci"][0] <= 0 <= v["ci"][1] else ""))
            rows.append(line(t if j == 0 else "", u, *cells))
        if i < 3:
            rows.append(r"\addlinespace")
    table("s_better", "Cost advantage of gates with better models over their controls.", "s:tab:better", "llrrrrrr",
          [r" & & \multicolumn{3}{c}{Against matched threshold [\%]} & \multicolumn{3}{c}{Against wear gate [\%]} \\", r"\cmidrule(lr){3-5}\cmidrule(l){6-8}", line("Forests", "Gate", *["5", "10", "20"] * 2)], rows,
          f"Means over {d['replicates']} separate replicates at cost ratios of 5, 10, and 20; positive values favor the gate. The letter a marks values whose 95\\% interval contains zero. All policies use the tuned life model. The gate without an explanation passes an action when the mean forest probability is high enough.", "footnotesize", sep="5pt")


def faults2():
    d = read(A.faults2, "summary.json")
    rows, full = [], []
    for r in d["table"]:
        name = SYSTEM2[r["system"]] if r["stage"] == "account" else ""
        rows.append(line(name, STAGE[r["stage"]], r["relevant"], r["E"], r["E+"], r["C1"], r["C2"], r["alarm_E"], r["alarm_E+"], r["alarm_C2"]))
        full.append(line(name, STAGE[r["stage"]], r["faults"], r["crash"] + r["timeout"], r["unresolved"], r["irrelevant"], r["relevant"], r["E"], r["E+"], r["C1"], r["C2"], r["C2_not_E+"], r["E+_not_C2"], r["executions"], r["executions_C1"]))
        if r["stage"] == "accept" and r["system"] != "S8":
            rows.append(r"\addlinespace")
            full.append(r"\addlinespace")
    add = lambda k: sum(r[k] for r in d["table"])      # noqa: E731
    rows += [r"\midrule", line("All systems", "", *[add(k) for k in ("relevant", "E", "E+", "C1", "C2", "alarm_E", "alarm_E+", "alarm_C2")])]
    table("m_faults2", "Improved checks in three evaluators written by another programmer.", "tab:faults2", "llrrrrrrrr",
          [r" & & & \multicolumn{4}{c}{Relevant faults found by} & \multicolumn{3}{c}{False alarms} \\", r"\cmidrule(lr){4-7}\cmidrule(l){8-10}",
           r"System & Part & \shortstack{Relevant\\faults} & \shortstack{Established\\tests} & \shortstack{Tests with\\expected values} & \shortstack{First\\version} & \shortstack{Improved\\checks} & Tests & \shortstack{With exp.\\values} & Improved \\"], rows,
          "Tests with expected values spend half of their runs on random cases scored by a separate program. All procedures except the basic checks have the same number of runs. False alarms are counted on 40 correct evaluators per system.", star=True, place="t", full=True, sep="4pt")
    table("s_faults2", "Seeded faults in the three evaluators of the second series.", "s:tab:faults2", "llrrrrrrrrrrrrr",
          [r" & & \multicolumn{5}{c}{Faults} & \multicolumn{6}{c}{Relevant faults found by} & \multicolumn{2}{c}{Runs} \\", r"\cmidrule(lr){3-7}\cmidrule(lr){8-13}\cmidrule(l){14-15}",
           line("System", "Part", "All", "Crash", "Unres.", "Minor", "Rel.", "E", "E+", "C1", "C2", "Only C2", "Only E+", "C2", "C1")], full,
          "E, established tests; E+, established tests with random cases and expected values; C1, basic checks; C2, improved checks; only C2 and only E+, found by one of these two alone. E and E+ have the runs of C2.", "scriptsize", sep="3pt")
    x, rows = read(A.faults2, "first_random_cases.json"), []
    for s in ("S1", "S2", "S3", "S4", "S5"):
        q = [v for v in x["rows"] if v["system"] == s]
        rows.append(line(SYSTEM[s], len(q), sum(v["established"] for v in q), sum(v["hand_scored"] for v in q), num(x["by_system"][s], 0)))
    rows += [r"\midrule", line("All systems", x["faults"], x["established"], x["hand_scored"], f"{num(x['median'], 0)} ({x['range'][0]} to {x['range'][1]})")]
    table("s_random", "Accounting faults of the first series found by random cases with expected values.", "s:tab:random", "lrrrr", [line("System", "Relevant faults", "Established tests", "Hand-scored cases", "Random cases")], rows,
          "The last column is the median over 200 sets of random cases, with the range in the last row. Every set has as many cases as the mechanism check.", "footnotesize")
    g, rows = read(A.faults2, "graded.json")["rows"], []
    for kind, level in [("share", v) for v in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)] + [("block", v) for v in (2, 4, 8, 16)]:
        q = [v for v in g if v["kind"] == kind and v["level"] == level]
        rng = lambda k: f"{num(100 * min(v[k] for v in q), 0)} to {num(100 * max(v[k] for v in q), 0)}"      # noqa: E731, B023
        rows.append(line({"share": f"{100 * level:.0f}\\% of the scores stay in place", "block": f"Shuffle only within blocks of {level}"}[kind], rng("effect_lost"), rng("first_version"), rng("improved")))
        if (kind, level) == ("share", 1.0):
            rows.append(r"\addlinespace")
    table("s_graded", "Graded faults in the construction of the shuffled control.", "s:tab:graded", "llll", [line("Fault", "Effect lost [\\%]", "Found by basic check [\\%]", "Found by improved check [\\%]")], rows,
          "Ranges over the four systems with a control. Effect lost is the part of the difference between treatment and control that disappears. The basic check builds the control 40 times and fails below 30 changes of the best candidate, the improved one 200 times and below 190; both detection rates are shares of 200 repetitions.", "footnotesize")


if __name__ == "__main__":
    for name, fn in (("carried", carried), ("side", side), ("nested", nested), ("faults", faults), ("extra", extra), ("loop", loop), ("better", better), ("faults2", faults2)):
        if not A.only or name in A.only:
            fn()
