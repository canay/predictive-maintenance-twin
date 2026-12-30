"""Set D: the 24 domain faults of protocol Appendix 1, as illustration only. Faults 1, 7, 13, 14 and 19 were observed in practice.

A code fault replaces text in the source of one reference function. A setting fault leaves the code correct and changes the gate
thresholds or, for fault 19, the paired differences to which the test is applied.
"""
import inspect

import numpy as np

import systems as S

PERM = "perm = rng.permutation(len(idx))"
VALUE = "value = scores[idx[perm[k]]]"
CREDIT = "cycles += act[e] + 1"
PEAKS = "peaks = np.sort((np.abs(m) / s).max(axis=1))"
ROWS = [
    ("Accounting", "every mode credited", "S1", "account", [("if mode[e] < 2:", "if mode[e] < 5:")]),
    ("Accounting", "one unaffected mode credited", "S1", "account", [("if mode[e] < 2:", "if mode[e] < 3:")]),
    ("Accounting", "credit without shortening the cycles", "S1", "account", [(CREDIT, "cycles += T[e]")]),
    ("Accounting", "cycles shortened without credit", "S1", "account", [(CREDIT, "failures += 1\n                cycles += act[e] + 1")]),
    ("Accounting", "action at the terminal cycle counted as prevention", "S1", "account", [("act[e] < T[e] - 1", "act[e] <= T[e] - 1")]),
    ("Accounting", "no downtime for a wasted action", "S1", "account",
     [('down = replaced * par["dp"]', 'useful = sum(1 for e in range(len(T)) if 0 <= act[e] < T[e] - 1 and mode[e] < 2)\n    down = useful * par["dp"]')]),
    ("Control", "permutation undone by its own index", "S1", "control", [("best = idx[k]", "best = idx[perm[k]]")]),
    ("Control", "identity permutation from a reused seed", "S1", "control",
     [(PERM, "first = np.random.default_rng(7).permutation(len(idx))\n    perm = np.argsort(np.random.default_rng(7).permutation(len(idx)))[first]")]),
    ("Control", "permutation after the selection step", "S1", "control",
     [(VALUE, "value = scores[idx[k]]"), ("return (best,)", "chosen = [best]\n    return tuple(chosen[i] for i in rng.permutation(len(chosen)))")]),
    ("Control", "permutation of a column the gate does not read", "S1", "control",
     [(PERM, 'perm = rng.permutation(len(idx))\n    table = {"score": list(scores), "age": list(range(len(scores)))}\n    table["age"] = [table["age"][idx[j]] for j in perm]'),
      (VALUE, 'value = table["score"][idx[k]]')]),
    ("Control", "permutation outside the candidate cycles", "S1", "control",
     [(PERM, "rest = [i for i in range(len(scores)) if eligible[i] <= 0]\n    scores, kept = list(scores), [scores[i] for i in rest]\n"
       "    for a, b in zip(rest, rng.permutation(len(rest))):\n        scores[a] = kept[b]\n    perm = np.arange(len(idx))")]),
    ("Control", "permutation of 5% of the cycles", "S1", "control",
     [(PERM, "perm = np.arange(len(idx))\n    part = rng.choice(len(idx), int(np.floor(0.05 * len(idx) + rng.random())), replace=False)\n    perm[part] = perm[rng.permutation(part)]")]),
    ("Acceptance", "error and R2 thresholds with different tolerances", "S1", "accept", {"g_nrmse": 0.20, "g_r2": 0.99}),
    ("Acceptance", "order-dependent inputs in a symmetric system", "S2", "accept", [("s = sorted(state)", "s = list(state)")]),
    ("Acceptance", "target range taken from training data", "S1", "accept", [("/ (hi - lo)", "/ (max(TRAIN) - min(TRAIN))")]),
    ("Acceptance", "threshold below the noise floor", "S1", "accept", {"g_nrmse": 0.0005}),
    ("Acceptance", "threshold that a constant predictor passes", "S1", "accept", {"g_nrmse": 0.50, "g_r2": -0.50}),
    ("Acceptance", "one average over targets of different scale", "S3", "accept", [("d = abs(p[i] - y[i]) / y[i]", "d = abs(p[i] - y[i]) / (sum(y) / n)")]),
    ("Inference", "studentized maximum on concentrated differences", "S2", "infer", {}),
    ("Inference", "cycles resampled instead of episodes", "S2", "infer",
     [("n = D.shape[0]", "w = rng.normal(0, 1, (D.shape[0], 5, D.shape[1])) * D.std(axis=0)\n    D = (D[:, None, :] + w - w.mean(axis=1, keepdims=True)).reshape(-1, D.shape[1])\n"
       "    n = D.shape[0]")]),
    ("Inference", "no centring under the null", "S2", "infer", [("centred = D - mean", "centred = D")]),
    ("Inference", "one-sided quantile for a two-sided statement", "S2", "infer", [(PEAKS, "peaks = np.sort((m / s).max(axis=1))")]),
    ("Inference", "one resample index reused in all draws", "S2", "infer",
     [('draw = centred[rng.integers(0, n, (par["B"], n))]', 'draw = centred[np.repeat(rng.integers(0, n, (1, n)), par["B"], axis=0)]')]),
    ("Inference", "one pooled scale for contrasts of different size", "S2", "infer",
     [(PEAKS, "se = np.full(D.shape[1], se.mean())\n    s = np.repeat(s.mean(axis=1, keepdims=True), D.shape[1], axis=1)\n    " + PEAKS)])]
FAULTS = [{"number": i + 1, "class": r[0], "fault": r[1], "system": r[2], "stage": r[3], "kind": "setting" if isinstance(r[4], dict) else "code",
           "function": "S2_predict" if i + 1 == 14 else f"{r[2]}_{r[3]}", "change": r[4]} for i, r in enumerate(ROWS)]
TRAIN = S.stream("S1", "geometry", 5).uniform(0, 28, 200).tolist()     # training targets with twice the range of the test targets


def concentrated(n=30, k=3):
    """Paired differences in which most rows are zero and one row carries nearly all of the variance."""
    rng = S.stream("S2", "geometry", 3)
    d = np.where(rng.random((n, k)) < 0.7, 0.0, rng.normal(0, 1, (n, k)))
    d[0] = 60.0
    return d - d.mean(axis=0)


def source(d):
    src = inspect.getsource(S.REFERENCE[d["function"]])
    for old, new in d["change"]:
        assert src.count(old) == 1, (d["number"], src.count(old))
        src = src.replace(old, new)
    return src


def make(d):
    """Functions, parameter record and data geometry of one domain fault."""
    par, geometry = S.setting(d["system"], 10), concentrated() if d["number"] == 19 else None
    if d["kind"] == "setting":
        return dict(S.REFERENCE), {**par, **d["change"]}, geometry
    space = {**vars(S), "TRAIN": TRAIN}
    exec(compile(source(d), f"fault {d['number']}", "exec"), space)
    return {**S.REFERENCE, d["function"]: space[d["function"]]}, par, geometry
