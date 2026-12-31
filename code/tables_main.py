"""Tables of the revised article and supplement for the results under the renewal rule. Every number comes from a result file.

    python code/tables_main.py OUT_DIR [--only NAME ...]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tables_base as B  # noqa: E402  (number format and table layout)

num, table, line, read, pv = B.num, B.table, B.line, B.read, B.pv
RATIOS = B.RATIOS
V2 = B.EXP / "study1_main_comparison/results"
FAM = ["abs_top2", "signed_top", "signed_share", "wear_reset"]
NAME = {"abs_top2": "Absolute top-2", "signed_top": "Signed top-$k$", "signed_share": "Signed share", "wear_reset": "Wear reset"}
SYSTEM = {**B.SYSTEM, **B.SYSTEM2}


def by_ratio(fn):
    rows = []
    for r in RATIOS:
        for f in FAM:
            rows.append(line(r if f == FAM[0] else "", NAME[f], *fn(r, f)))
        if r != RATIOS[-1]:
            rows.append(r"\addlinespace")
    return rows


def ci(v, d=2):
    m, (lo, hi) = (v["percent"], v["ci"]) if isinstance(v, dict) else (v[0], v[1:3])
    return f"{num(m, d)} [{num(lo, d)}, {num(hi, d)}]"


def whole(x):
    return f"{x:.0f}" if x == int(x) else f"{x:.1f}"


def article():
    c, p = read(V2, "contrasts.json")["0"], read(V2, "confirmatory.json")["cells"]
    s = lambda r, a: [whole(c["settings"][f"{r}|{a}"]["median_h"]), num(c["settings"][f"{r}|{a}"]["actions"], 1)]  # noqa: E731
    table("s_settings", "Selected thresholds, actions per 400 episodes, and adjusted $p$-values of the confirmatory comparison.", "s:tab:settings", "clrrrrrrrrrrr",
          [r" & & \multicolumn{2}{c}{Gate} & \multicolumn{2}{c}{Matched} & \multicolumn{2}{c}{Wear gate} & \multicolumn{2}{c}{Shuffled} & \multicolumn{2}{c}{Ungated} & \\",
           r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}\cmidrule(lr){11-12}", line("Ratio", "Gate family", *["$h$", "Actions"] * 5, "Holm $p$")],
          by_ratio(lambda r, f: [*s(r, f"gate|{FAM.index(f)}"), *s(r, f"matched|{FAM.index(f)}"), *s(r, f"wear|{FAM.index(f)}"), *s(r, f"shuffled|{FAM.index(f)}"), *s(r, "ungated"), pv(p[f"{r}|{f}"]["p_holm"])]),
          "Medians of the threshold $h$ and mean numbers of actions over 200 replicates. The $p$-value tests whether the gate is cheaper than both the validation-matched threshold and the wear gate.", "scriptsize", full=True, sep="3pt")
    d1, d2, rows = read(B.A.faults, "summary.json")["total"], read(B.A.faults2, "summary.json")["table"], []
    tot = lambda t, k, q=None: sum(x[k] for x in t if q is None or x["system"] == q)  # noqa: E731
    some = lambda t, k, qs: sum(tot(t, k, q) for q in qs)  # noqa: E731
    first, apart, second = ("S1", "S2", "S3", "S4", "S5"), ("S3", "S4", "S5"), ("S6", "S7", "S8")
    for name, qs in (("First, five systems", first), ("First, three unrelated", apart)):
        rows.append(line(name, *[some(d1, k, qs) for k in ("mutants", "relevant", "p1")], "", some(d1, "p2", qs), "", some(d1, "p3", qs), *[f"{some(d1, k, qs)} of {40 * len(qs)}" for k in ("alarm_p1", "alarm_p2")]))
    rows.append(line("Second, three systems", *[some(d2, k, second) for k in ("faults", "relevant", "E", "E+", "C1", "C2")], "", *[f"{some(d2, k, second)} of {40 * len(second)}" for k in ("alarm_E", "alarm_C2")]))
    table("m_faults", "Relevant seeded faults found by tests and checks, and false alarms on correct evaluators, in both experiments.", "tab:faults", "lrrrrrrrrr",
          [r" & \multicolumn{2}{c}{Faults} & \multicolumn{5}{c}{Relevant faults found by} & \multicolumn{2}{c}{False alarms} \\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-8}\cmidrule(l){9-10}",
           r"Experiment & Seeded & Relevant & \shortstack{Established\\tests} & \shortstack{Tests with\\expected values} & \shortstack{Checks, first\\version} & \shortstack{Checks,\\improved} & \shortstack{Tests or\\checks} & Tests & Checks \\"], rows,
          "All procedures have the same number of runs within an experiment, except for the first version of the checks in the second one, which has fewer.", star=True, place="pos=!ht", full=True, size="footnotesize", sep="3pt")



def original_arms():
    """Thresholds and actions of all arms of the original experiment, with the original selection."""
    import csv
    import statistics as st
    rows = list(csv.DictReader(open(B.ROOT / "experiments/study1_original/processed/family_evaluation_rows.csv", encoding="utf-8")))
    key = dict(zip(FAM, ("abs_existing", "signed_top", "signed_share", "counterfactual_reset")))
    assert set(key.values()) <= {r["family"] for r in rows}

    def cells(r, f):
        q = [x for x in rows if int(x["ratio"]) == r and x["family"] == key[f]]
        assert len(q) == 75, (r, f, len(q))
        out = []
        for h, n in (("h", "gate_n_prev"), ("ungated_h", "ungated_n_prev"), ("matched_h", "matched_n_prev")):
            v = sorted(float(x[h]) for x in q)
            out += [f"{v[0]:.0f}--{v[-1]:.0f}" if v[0] != v[-1] else f"{v[0]:.0f}", num(st.mean(float(x[n]) for x in q), 1)]
        return out
    table("s_origarms", "Thresholds and actions per 400 episodes in the original pools.", "s:tab:origarms", "clrrrrrr",
          [r" & & \multicolumn{2}{c}{Gate} & \multicolumn{2}{c}{Ungated} & \multicolumn{2}{c}{Evaluation-matched} \\", r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){7-8}", line("Ratio", "Gate family", *["$h$", "Actions"] * 3)],
          by_ratio(cells), "Range of the threshold $h$ and mean number of actions over five validation selections and 15 evaluation pools.", "footnotesize", sep="5pt")


def repeated():
    x, p = read(V2, "contrasts.json"), read(V2, "confirmatory.json")["cells"]
    g, st = x["0"]["gates"], x["0"]["settings"]
    k = lambda r, f: g[f"{r}|{f}"]  # noqa: E731
    table("s_primary", "Confirmatory comparison in full.", "s:tab:primary", "rlrllrr", [line("Ratio", "Family", "Gate cost", "Matched minus gate [\\%]", "Wear gate minus gate [\\%]", "$p$", "Holm $p$")],
          by_ratio(lambda r, f: [num(st[f"{r}|gate|{FAM.index(f)}"]["rate"], 5), ci(k(r, f)["matched"]), ci(k(r, f)["wear"]), pv(p[f"{r}|{f}"]["p"]), pv(p[f"{r}|{f}"]["p_holm"])]),
          "Mean paired difference divided by the mean cost of the control, with 95\\% percentile bootstrap intervals over 200 replicates; positive values favor the gate. $p$ is the larger of the two one-sided sign-flip values.", "scriptsize", sep="4pt")
    dz = lambda v: f"{num(v['dz'])} [{num(v['dz_ci'][0])}, {num(v['dz_ci'][1])}]"  # noqa: E731
    table("s_effect", "Standardized paired effects of the confirmatory comparison.", "s:tab:effect", "rllrlr", [line("Ratio", "Family", "Effect, matched", "Gate cheaper", "Effect, wear gate", "Gate cheaper")],
          by_ratio(lambda r, f: [dz(k(r, f)["matched"]), k(r, f)["matched"]["cheaper"], dz(k(r, f)["wear"]), k(r, f)["wear"]["cheaper"]]),
          "The effect is the mean paired difference divided by its standard deviation over replicates; positive values favor the gate. Gate cheaper counts the replicates, out of 200, in which the gate had the lower cost.", "footnotesize")
    table("s_secondary", "Cost differences between the gates and the other controls.", "s:tab:secondary", "rlllll", [line("Ratio", "Family", "Ungated [\\%]", "Fine threshold [\\%]", "Shuffled [\\%]", "Shuffled between tools [\\%]")],
          by_ratio(lambda r, f: [ci(k(r, f)[c]) for c in ("ungated", "fine", "shuffled", "episode_shuffled")]),
          "Control minus gate cost in percent of the control cost; positive values favor the gate, and no test is attached. The fine threshold is an ungated policy chosen among all thresholds from 0 to 60 cycles or never. The shuffled gate moves decisions between cycles with a similar predicted life. In the last column a tool receives the whole sequence of decisions of another tool of its type.", "scriptsize", sep="3.6pt")
    o, lev, rows = read(V2, "outcomes.json")["0"]["e4"], read(V2, "levels.json")["0"], []
    for r in RATIOS:
        for i, (a, t) in enumerate((("ungated", "Ungated"), *[(f"gate|{j}", f"{NAME[f]} gate") for j, f in enumerate(FAM)], *[(f"matched|{j}", f"Matched to {NAME[f].lower()}") for j, f in enumerate(FAM)],
                                    *[(f"wear|{j}", f"Wear gate, {n} candidates") for j, n in enumerate((10, 60, 90, 150))], ("wear_limit", "Wear limit"), ("wear_limit_by_type", "Wear limit per type"))):
            v, q = o[f"{r}|{a}"], st.get(f"{r}|{a}")
            e = v["per_1000"]
            rows.append(line(r if i == 0 else "", t, whole(q["median_h"]) if q else "", num(e["act"], 2), num(e["fail_wear"], 2), num(e["fail_other"], 2), num(v["B"][2], 2), num(100 * v["F"][2], 1), num(lev[str(r)]["policies"][a][0], 2)))
        if r != 20:
            rows.append(r"\addlinespace")
    head = [r"Ratio & Policy & \shortstack{$h$ or\\limit} & \shortstack{Replace-\\ments} & \shortstack{TWF,\\OSF} & \shortstack{Other\\failures} & \shortstack{$B_{15}$\\$\times$1{,}000} & \shortstack{FA30\\{[}\%{]}} & \shortstack{Above least\\cost {[}\%{]}} \\"]
    body = "\n".join(["\\begin{scriptsize}", "\\setlength{\\tabcolsep}{3pt}", "\\begin{longtable}{@{}rlrrrrrrr@{}}", "\\caption{Median settings and mean events per 1{,}000 operating cycles of the main policies in 200 replicates.}\\label{s:tab:arms}\\\\", "\\toprule", *head, "\\midrule", "\\endfirsthead",
                      "\\toprule", *head, "\\midrule", "\\endhead", "\\bottomrule", "\\endfoot", *rows, "\\end{longtable}", "\\end{scriptsize}"])
    (B.OUT / "s_arms.tex").write_text(body + "\n", encoding="utf-8", newline="\n")
    print("yazildi: s_arms")
    e6 = read(V2, "outcomes.json")["0"]["e6"]
    table("s_equal", "Cost differences when both sides search the same number of different policies.", "s:tab:equal", "rlrrrrlrl",
          [r" & & \multicolumn{3}{c}{Different policies} & \multicolumn{2}{c}{Wear gate minus gate [\%]} & \multicolumn{2}{c}{Ungated minus gate [\%]} \\", r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(l){8-9}",
           line("Ratio", "Family", "Gate", "Wear gate", "Ungated", "Full", "Equal search", "Full", "Equal search")],
          by_ratio(lambda r, f: [*[num(v, 1) for v in e6[f"{r}|{FAM.index(f)}"]["n"]], num(k(r, f)["wear"]["percent"]), ci(e6[f"{r}|{FAM.index(f)}"]["wear"]), num(k(r, f)["ungated"]["percent"]), ci(e6[f"{r}|{FAM.index(f)}"]["ungated"])]),
          "Policies count as different if their actions on the validation data differ. In the equal search the larger side is reduced to the number of different policies of the smaller one, 200 times at random in every replicate, and the costs are averaged. Negative values mean that the gate is costlier.", "scriptsize", sep="3.4pt")
    ag, rows = x["0"]["against_ungated"], []
    for r in RATIOS:
        for i, (a, t) in enumerate((("ungated", "Ungated"), ("wear_limit", "Wear limit"), ("wear_limit_by_type", "Wear limit per type"), ("age_limit", "Age limit"), ("wear|1", "Wear gate, 60 candidates"), ("fine", "Fine threshold"), ("v1_ungated|-1", "Ungated, mode-aware choice"))):
            lim = " / ".join(whole(v) for v in x["0"]["by_type"][str(r)]) if a == "wear_limit_by_type" else whole(st[f"{r}|{a}"]["median_h"])
            rows.append(line(r if i == 0 else "", t, lim, "reference" if a == "ungated" else ci(ag[f"{r}|{a}"]), ci(lev[str(r)]["policies"][a])))
        if r != 20:
            rows.append(r"\addlinespace")
    table("s_rules", "Policies without an explanation gate compared with the ungated policy and with the least possible cost.", "s:tab:rules", "rllll", [line("Ratio", "Policy", "Median limit or $h$", "Saving against ungated [\\%]", "Above the least cost [\\%]")], rows,
          "Limits are minutes of tool wear, for types L, M, and H where three values are given, cycles for the age limit, and cycles of predicted life otherwise. Negative savings mean that the policy is costlier than the ungated one. The distance to the least cost is computed as in Table~\\ref{s:tab:levels}.", "scriptsize", sep="4pt")
    aw = x["0"]["aware"]
    table("s_twobytwo", "Ungated policy minus gate for both rules of selection and of scoring in the new replicates.", "s:tab:twobytwo", "rllll",
          [r" & & \multicolumn{2}{c}{Selected with the renewal rule} & Selected with the mode-aware rule \\", r"\cmidrule(lr){3-4}\cmidrule(l){5-5}", line("Ratio", "Family", "Renewal scores [\\%]", "Mode-aware scores [\\%]", "Mode-aware scores [\\%]")],
          by_ratio(lambda r, f: [ci(k(r, f)["ungated"]), ci(aw[f"{r}|{f}"]["ungated"]), ci(aw[f"{r}|{f}"]["ungated, chosen by the rule"])]), "In percent of the cost of the ungated policy; positive values favor the gate. The columns repeat the three steps of Table~5 of the article in 200 new replicates.", "scriptsize", sep="4pt")


def exact():
    e, a, lv, rows = read(V2, "exact.json"), read(V2, "audit.json"), read(V2, "levels.json"), []
    for r in RATIOS:
        for i, (q, t) in enumerate((("renewal", "New tool after every failure"), ("stays", "Tool stays after a shock"), ("mode_aware", "Mode-aware rule"))):
            v = e[str(r)][q]
            rows.append(line(r if i == 0 else "", t, num(1000 * v["least_cost"], 2), " / ".join(str(m) for m in v["ages"]), " / ".join(whole(m) for m in v["wear"]), num(100 * (v["never"] / v["least_cost"] - 1), 1) if "never" in v else "",
                             num(100 * (v["cost_of_ages_chosen_by_mode_aware"] / v["least_cost"] - 1), 2) if "never" in v else ""))
        if r != 20:
            rows.append(r"\addlinespace")
    table("s_exact", "Least long-run cost and the replacement ages that reach it, computed without simulation.", "s:tab:exact", "rlrllrr",
          [r"Ratio & Machine or rule & \shortstack{Cost, 1{,}000\\cycles} & \shortstack{Ages, L / M / H\\{[}cycles{]}} & \shortstack{Wear, L / M / H\\{[}min{]}} & \shortstack{Never\\act {[}\%{]}} & \shortstack{Mode-aware\\ages {[}\%{]}} \\"], rows,
          "The last two columns give the additional cost of never replacing a tool and of the ages that the mode-aware rule prefers.", "scriptsize", sep="4pt")
    rows = []
    for g in a["10"]["renewal"]:
        t = e["10"]["by_wear_limit"][g]
        run = lambda q: f"{num(1000 * a['10'][q][g]['running'], 1)} ({num(1000 * a['10'][q][g]['se'], 1)})"  # noqa: E731, B023
        rows.append(line(g, num(1000 * t["renewal"], 1), run("renewal"), num(1000 * t["mode_aware"], 1), num(1000 * t["stays"], 1), run("stays")))
    table("s_audit", "Cost per 1{,}000 cycles of common wear limits at a cost ratio of 10.", "s:tab:audit", "rrrrrr",
          [r" & \multicolumn{3}{c}{New tool after every failure} & \multicolumn{2}{c}{Tool stays after a shock} \\", r"\cmidrule(lr){2-4}\cmidrule(l){5-6}", line("Wear limit [min]", "Exact", "Running machines", "Mode-aware rule", "Exact", "Running machines")], rows,
          "The exact cost with a new tool is also the long-run value of the renewal rule. Running machines: 400 sets of 40 machines with 500 counted cycles, standard errors in parentheses. Costs above 200~min hardly differ between the rules, because few tools live that long.", "footnotesize")
    rows = []
    for s, t in (("0", "Simulated mix"), ("1", "Scenario 1"), ("2", "Scenario 2")):
        for r in RATIOS:
            v, q = lv[s][str(r)], lv[s][str(r)]["policies"]
            rows.append(line(t if r == 5 else "", r, num(1000 * v["least_cost"], 1), num(v["mode_aware_overstatement"], 1), *[num(q[b][0], 2) for b in ("ungated", "gate|0", "gate|1", "gate|2", "gate|3", "wear|1", "wear_limit")]))
        if s != "2":
            rows.append(r"\addlinespace")
    table("s_levels", "Least cost for three mixes of failure modes and distance of the policies to it.", "s:tab:levels", "lrrrrrrrrrr",
          [r" & & & & \multicolumn{7}{c}{Cost above the least cost [\%]} \\", r"\cmidrule(l){5-11}",
           r"Mix & Ratio & \shortstack{Least cost,\\1{,}000 cycles} & \shortstack{Mode-aware\\excess [\%]} & Ungated & \shortstack{Absolute\\top-2} & \shortstack{Signed\\top-$k$} & \shortstack{Signed\\share} & \shortstack{Wear\\reset} & \shortstack{Wear\\gate} & \shortstack{Wear\\limit} \\"], rows,
          "Mode-aware excess is the amount by which the mode-aware rule overstates the cost of the best replacement ages. The cost of a policy is its difference from the chosen wear limit in the same pool plus the exact cost of that limit. The wear gate has 60 candidates.", "scriptsize", sep="3.4pt")


def running():
    d = read(V2, "running.json" if (V2 / "running.json").is_file() else "running_partial.json")
    for v, name, title in (("new_tool", "s_runa", "a new tool after every failure"), ("tool_stays", "s_runb", "the tool kept after a shock")):
        c = d[v]["contrasts"]
        table(name, f"Cost differences on running machines with {title}.", f"s:tab:{name[2:]}", "rlllll", [line("Ratio", "Family", "Matched [\\%]", "Wear gate [\\%]", "Ungated [\\%]", "Wear limit [\\%]")],
              by_ratio(lambda r, f: [ci(c[f"{r}|{f}"][k]) for k in ("matched", "wear", "ungated", "wear_limit")]),  # noqa: B023
              f"Control minus gate cost in percent of the control cost over {d['replicates']} replicates with 40 machines and 500 counted cycles each; positive values favor the gate.", "scriptsize", sep="3.6pt")
    rows, n = [], d["new_tool"]
    for r in RATIOS:
        for i, (a, t) in enumerate((("ungated", "Ungated"), ("gate|0", "Absolute top-2 gate"), ("gate|1", "Signed top-$k$ gate"), ("gate|2", "Signed share gate"), ("gate|3", "Wear reset gate"), ("matched|1", "Matched to signed top-$k$"), ("wear|1", "Wear gate, 60 candidates"),
                                    ("age_limit", "Age limit"), ("mode_aware_ungated", "Ungated, mode-aware choice"))):
            rows.append(line(r if i == 0 else "", t, ci(n["rules"][f"{r}|{a}|renewal"]), ci(n["rules"][f"{r}|{a}|mode_aware"]), ci(n["levels"][f"{r}|{a}"]), ci(d["tool_stays"]["levels"][f"{r}|{a}"])))
        if r != 20:
            rows.append(r"\addlinespace")
    table("s_runrules", "Accounting rules compared with running machines, and cost of the policies on them.", "s:tab:runrules", "rlllll",
          [r" & & \multicolumn{2}{c}{Rule minus running machines [\%]} & \multicolumn{2}{c}{Above the least cost on machines [\%]} \\", r"\cmidrule(lr){3-4}\cmidrule(l){5-6}", line("Ratio", "Policy", "Renewal rule", "Mode-aware rule", "New tool", "Tool stays")], rows,
          "All costs are taken relative to the chosen wear limit, whose exact cost is known under both rules and for both machines. The machines with a new tool after every failure serve for the comparison with the rules. The last policy of each ratio has its threshold chosen with the mode-aware rule.", "scriptsize", sep="2pt")
    rows = []
    for v, t in (("new_tool", "New tool"), ("tool_stays", "Tool stays")):
        for r in RATIOS:
            q = d[v]["oracles"][str(r)]
            rows.append(line(t if r == 5 else "", r, ci(q["ages_of_least_cost"]), ci(q["knows_mode"]), ci(q["perfect"]), ci(q["mode_aware_selection"])))
        if v == "new_tool":
            rows.append(r"\addlinespace")
    table("s_oracles", "Cost saved against the ungated policy on running machines.", "s:tab:oracles", "lrllll", [r"Machine & Ratio & \shortstack{Ages of\\least cost} & \shortstack{Knows the\\next cause} & \shortstack{Perfect\\timing} & \shortstack{Chosen with the\\mode-aware rule} \\"], rows,
          "In percent of the cost of the ungated policy; positive values are savings. The second policy acts like the ungated one but never if a shock comes next, with a threshold chosen on the other half of the replicates. The third acts in a cycle without a failure if a wear-related failure would follow in the next cycle. Both need knowledge of the future.", "scriptsize", sep="4pt")


def sensitivity():
    o, x = read(V2, "outcomes.json"), read(V2, "contrasts.json")
    rows, c = [], o["0"]["counts"]
    for t, kind, cuts in (("Early-action burden, cycles of lead beyond the cutoff", "B", (5, 10, 15, 20, 30)), ("Share of actions with a longer lead or before a shock", "F", (10, 20, 30, 40))):
        for i, q in enumerate(cuts):
            cells = [c[f"{kind}{q}|cycles"], c[f"{kind}{q}|all_cycles"], c[f"{kind}{q}|act"], c[f"{kind}w{q}|cycles"]]
            rows.append(line(t if i == 0 else "", q, *[f"{a} / {b}" for a, b in cells]))
        if kind == "B":
            rows.append(r"\addlinespace")
    table("s_timing", "Number of the 12 combinations in which the gate has the larger timing outcome than its control.", "s:tab:burden", "p{0.27\\textwidth}rrrrr", [r"Outcome & Cutoff & \shortstack{Per operating\\cycle} & \shortstack{Common\\exposure} & \shortstack{Per\\action} & \shortstack{Wear-related\\endings only} \\"], rows,
          "Each entry counts against the matched threshold / against the wear gate. The common exposure is the number of cycles without any action, the same for all policies. The last column counts actions before wear-related failures only, per operating cycle of the policy.", "footnotesize")
    rows = []
    for s, t in (("0", "Simulated mix"), ("1", "Scenario 1"), ("2", "Scenario 2")):
        v = o[s]
        rows.append(line(t, v["replicates"], num(100 * v["share"], 1), num(v["wear"], 1), num(v["life_error"], 2), *[num(100 * q, 1) for q in v["pass"]]))
    table("s_populations", "Failure modes, tool wear, and models in the three mixes.", "s:tab:populations", "lrrrrrrrr",
          [r" & & & & & \multicolumn{4}{c}{Share of candidate cycles with an open gate [\%]} \\", r"\cmidrule(l){6-9}",
           r"Mix & Replicates & \shortstack{TWF and\\OSF [\%]} & \shortstack{Mean\\wear [min]} & \shortstack{Life error at\\decisions} & \shortstack{Absolute\\top-2} & \shortstack{Signed\\top-$k$} & \shortstack{Signed\\share} & \shortstack{Wear\\reset} \\"], rows,
          "The life error is the root-mean-square error in cycles, measured in episodes that end by TWF or OSF at cycles with a predicted life of at most 40.", "footnotesize", sep="2.6pt")
    for s in ("1", "2"):
        g = x[s]["gates"]
        table(f"s_scenario{s}", f"Cost differences in scenario {s}.", f"s:tab:scenario{s}", "rlllll", [line("Ratio", "Family", "Matched [\\%]", "Wear gate [\\%]", "Ungated [\\%]", "Shuffled [\\%]")],
              by_ratio(lambda r, f: [ci(g[f"{r}|{f}"][k]) for k in ("matched", "wear", "ungated", "shuffled")]), "Control minus gate cost in percent of the control cost over 50 replicates; positive values favor the gate.", "scriptsize", sep="3.6pt")  # noqa: B023
    rows, names = [], ("Full effect", "Fails in 25\\%", "Fails in 50\\%", "Notice of 2 cycles", "Notice of 5 cycles")
    for s, t in (("0", "Simulated mix"), ("1", "Scenario 1"), ("2", "Scenario 2")):
        for ci_, n in enumerate(names):
            v = [o[s]["e5"][f"{ci_}|{r}|{f}"] for r in RATIOS for f in range(4)]
            span = lambda k: f"{num(min(q[k][0] for q in v))} to {num(max(q[k][0] for q in v))}"  # noqa: E731, B023
            rows.append(line(t if ci_ == 0 else "", n, span("matched"), span("wear"), span("ungated"), sum(q["matched"][2] < 0 and q["wear"][2] < 0 for q in v)))
        if s != "2":
            rows.append(r"\addlinespace")
    table("s_prevention", "Range of the 12 cost differences under five assumptions about a replacement.", "s:tab:prevention", "llrrrr",
          [r" & & \multicolumn{3}{c}{Control minus gate [\%]} & \\", r"\cmidrule(lr){3-5}", r"Mix & Effect of a replacement & Matched & Wear gate & Ungated & \shortstack{Both intervals\\below zero} \\"], rows,
          "All policies are selected anew under each assumption. The last column counts the combinations, out of 12, in which the 95\\% intervals against the matched threshold and against the wear gate both lie below zero.", "footnotesize", sep="4pt")


def better():
    d, rows = read(B.A.extra, "improved_v2.json"), []
    c = d["cells"]
    for i, (s, t) in enumerate(B.SETS):
        for j, (f, u) in enumerate(B.FAMS5):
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
          f"Means over {d['replicates']} further replicates at cost ratios of 5, 10, and 20; positive values favor the gate. The letter a marks values whose 95\\% interval contains zero. All policies use the tuned life model and the renewal rule. The gate without an explanation passes an action when the mean forest probability is high enough.", "footnotesize", sep="4pt")


def external():
    """Published evaluator of another group: cost rates of its ordering policies per operating and per calendar time."""
    folder = B.EXP / "external_evaluator/results"
    if not folder.is_dir():
        return
    d = read(folder, "external.json")
    t, rows = d["decision"]["ordering"]["table"], []
    for r in d["ratios"]:
        cells = []
        for p in ("oh1", "doa"):
            v = t[r][p]
            cells += [num(1000 * v["program"], 2), num(1000 * v["record"], 2), num(v["gap_percent"], 2)]
        a = d["order"]["ordering"][r]
        rows.append(line(num(float(r), 2), *cells, num(a[0][0], 1, True), num(a[1][0], 1, True)))
    table("s_ext", "Published evaluator: cost of two ordering policies per 1{,}000 units of operating time and of calendar time.", "s:tab:ext", "rrrrrrrrr",
          [r" & \multicolumn{3}{c}{Threshold policy} & \multicolumn{3}{c}{Option assessment} & \multicolumn{2}{c}{Threshold against option [\%]} \\", r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-9}",
           r"\shortstack{Cost\\ratio} & \shortstack{Operating\\time} & \shortstack{Calendar\\time} & \shortstack{Difference\\{[\%]}} & \shortstack{Operating\\time} & \shortstack{Calendar\\time} & \shortstack{Difference\\{[\%]}} & \shortstack{Operating\\time} & \shortstack{Calendar\\time} \\"], rows,
          "The cost ratio is the price of a spare in stock over that of a machine that stands still, both per unit of time. The differences compare the cost per operating time with that per calendar time, and the last two columns the threshold policy with the option assessment. Every policy has "
          + f"{d['components']:,}".replace(",", "{,}") + " components.",
          "scriptsize", sep="4pt")


if __name__ == "__main__":
    for name, fn in (("article", article), ("original", original_arms), ("repeated", repeated), ("exact", exact), ("running", running), ("sensitivity", sensitivity), ("better", better), ("external", external)):
        if not B.A.only or name in B.A.only:
            fn()
