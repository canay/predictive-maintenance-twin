"""Freeze, mechanical mutation (Set M), valid evaluators (Set V), domain faults (Set D) and scoring (protocol items E2 to E7).

    python inject.py reference   checks and tests on the unchanged reference evaluators (may be repeated before the freeze)
    python inject.py freeze      hash of all files of the suite; possible once; no edit afterwards
    python inject.py valid       Set V: false alarms
    python inject.py mutate S3   Set M of one system: generation, execution, relevance, detection
    python inject.py domain      Set D: the 24 domain faults, illustration only
    python inject.py summary     inventory check, counts per system and stage, reading rule E7
"""
import ast
import hashlib
import inspect
import itertools
import json
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np

import checks as C
import set_d as D
import systems as S

warnings.filterwarnings("ignore")
np.seterr(all="ignore")
RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[1]
FROZEN = [RUN / "SPEC.md"] + [RUN / f"src/{n}.py" for n in ("systems", "checks", "set_d", "inject", "test_inject")]
LOCK = None                                         # the local lock check is not part of the archive
CAP, N_STUDY, N_INPUT, MIN_CHANGE, TIME_LIMIT = 400, 200, 10000, 10, 300.0
BASE = 10                                                              # parameter record of reference and faulty evaluators


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def frozen_ok():
    f = RUN / "freeze.json"
    if not f.is_file():
        raise SystemExit("not frozen")
    rec, now = json.loads(f.read_text(encoding="utf-8"))["files"], {p.name: sha(p) for p in FROZEN}
    if rec != now:
        raise SystemExit(f"frozen files changed: {[k for k in now if rec.get(k) != now[k]]}")


def save(name, obj):
    p = RUN / "results" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8", newline="\n")


# ------------------------------------------------------------------ Set M: five standard operators

SWAP = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Div, ast.Div: ast.Mult}
EDGE = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt}
NEG = {ast.Lt: ast.GtE, ast.LtE: ast.Gt, ast.Gt: ast.LtE, ast.GtE: ast.Lt, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq}


def sites(tree):
    """(node position, operator, variant) for every mutation site, in a fixed order.

    The negation of a condition that is one comparison equals the negated relational operator and is generated once.
    """
    out = []
    for i, n in enumerate(ast.walk(tree)):
        if isinstance(n, (ast.BinOp, ast.AugAssign)) and type(n.op) in SWAP:
            out.append((i, "arithmetic", 0))
        if isinstance(n, ast.Compare) and len(n.ops) == 1:
            if type(n.ops[0]) in EDGE:
                out.append((i, "relational_edge", 0))
            if type(n.ops[0]) in NEG:
                out.append((i, "relational_negated", 0))
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            out += [(i, "constant", k) for k in range(3)]
        if isinstance(n, (ast.If, ast.IfExp, ast.While)) and not (isinstance(n.test, ast.Compare) and len(n.test.ops) == 1):
            out.append((i, "condition_negated", 0))
        if isinstance(n, (ast.Assign, ast.AugAssign)):
            out.append((i, "assignment_removed", 0))
    return out


def mutate(source, site):
    tree = ast.parse(source)
    pos, op, k = site
    node = list(ast.walk(tree))[pos]
    if op == "arithmetic":
        node.op = SWAP[type(node.op)]()
    elif op == "relational_edge":
        node.ops = [EDGE[type(node.ops[0])]()]
    elif op == "relational_negated":
        node.ops = [NEG[type(node.ops[0])]()]
    elif op == "constant":
        c = node.value
        node.value = [c + 1, c - 1, 1 if c == 0 else 0][k]
    elif op == "condition_negated":
        node.test = ast.UnaryOp(ast.Not(), node.test)
    else:
        class Drop(ast.NodeTransformer):
            def generic_visit(self, n):
                super().generic_visit(n)
                return ast.copy_location(ast.Pass(), n) if n is node else n
        tree = Drop().visit(tree)
    return ast.unparse(ast.fix_missing_locations(tree))


def generate(s):
    """All mutants of one system; above CAP a sample stratified by stage."""
    out = []
    for stage in S.STAGES[s]:
        for fn in S.FUNCS[(s, stage)]:
            src = inspect.getsource(S.REFERENCE[fn])
            base, seen = ast.unparse(ast.parse(src)), set()
            for site in sites(ast.parse(src)):
                code = mutate(src, site)
                if code != base and code not in seen:
                    seen.add(code)
                    out.append({"system": s, "stage": stage, "function": fn, "operator": site[1], "site": list(site), "code": code})
    total = {g: sum(m["stage"] == g for m in out) for g in S.STAGES[s]}
    if len(out) > CAP:                                                # largest remainders, so that the strata add up to CAP
        rng, keep = np.random.default_rng([2612288001, int(s[1])]), []
        size = {g: CAP * total[g] // len(out) for g in total}
        for g in sorted(total, key=lambda g: -(CAP * total[g] % len(out)))[: CAP - sum(size.values())]:
            size[g] += 1
        for stage in S.STAGES[s]:
            keep += rng.choice([i for i, m in enumerate(out) if m["stage"] == stage], size[stage], replace=False).tolist()
        out = [out[i] for i in sorted(keep)]
        assert len(out) == CAP
    for i, m in enumerate(out):
        m["id"] = f"{s}-M{i:03d}"
    return out, total


def build(m):
    space = dict(vars(S))
    exec(compile(m["code"], m["id"], "exec"), space)
    return {**S.REFERENCE, m["function"]: space[m["function"]]}


def same(a, b):
    """Equal output up to rounding. Output of another shape or kind counts as different."""
    a, b = np.atleast_1d(np.asarray(a)), np.atleast_1d(np.asarray(b))
    if a.shape != b.shape or a.dtype.kind not in "biuf":
        return False
    a, b = a.astype(float), b.astype(float)
    return bool(np.all((a == b) | (np.abs(a - b) <= 1e-12 * np.maximum(1.0, np.abs(b)))))


# ------------------------------------------------------------------ studies, relevance, detection

def reference_studies(s):
    data = [S.build_study(s, "study", k) for k in range(N_STUDY)]
    return data, {g: [S.study(s, S.REFERENCE, S.REFERENCE, d, g) for d in data] for g in S.STAGES[s]}


def agrees(F, s, fn):
    """True when the function equals the reference on 10,000 random inputs; stops at the first difference."""
    rng = S.stream(s, "input", S.STAGES[s].index(next(g for g in S.STAGES[s] if fn in S.FUNCS[(s, g)])))
    for _ in range(N_INPUT):
        args = S.random_input(s, fn, rng)
        want = S.call(S.REFERENCE, fn, args)
        try:
            got = S.call(F, fn, args)
        except S.EvaluatorError:                                      # an error of the mutant is a difference
            return False
        if not same(got, want):
            return False
    return True


def assess(m, F, data, ref, par=None, geometry=None):
    """P0 (error or time limit in the studies), agreement on random inputs, relevance, verdicts of P1 and P2."""
    s, g, t, changed, marked = m["system"], m["stage"], time.perf_counter(), 0, S.guard(F)
    for d, r in zip(data, ref[g]):
        try:
            changed += S.study(s, marked, S.REFERENCE, d, g) != r
        except S.EvaluatorError as e:                                 # found by execution alone; other errors stop this program
            return {"status": "crash", "error": str(e)}
        if time.perf_counter() - t > TIME_LIMIT:
            return {"status": "timeout"}
    status = "unresolved" if agrees(marked, s, m["function"]) else "relevant" if changed >= MIN_CHANGE else "irrelevant"
    return {"status": status, "changed_studies": int(changed), **C.run_both(F, s, g, BASE, par, geometry)}


def reference_check(report=True, only=None):
    ok, out = True, {}
    for s in [only] if only else S.STAGES:
        for g in S.STAGES[s]:
            t, r = time.perf_counter(), C.run_both(S.REFERENCE, s, g, BASE)
            ok &= not r["p1"] and not r["p2"]
            if g == "infer":
                r["null_and_planted"] = C.trials(C.Tally(), S.REFERENCE, s, C.study_geometry(s), S.setting(s, BASE), S.stream(s, "p2", BASE, 5))
                r["geometry"] = C.geometry_warnings(C.study_geometry(s), S.stream(s, "geometry", 1))
            out[f"{s}_{g}"] = r
            if report:
                print(s, g, r, f"{time.perf_counter() - t:.1f}s", flush=True)
    if report and not only:
        save("reference.json", out)
    return ok


# ------------------------------------------------------------------ Set V: four valid code forms times ten parameter records

def forms(s):
    R, m = S.REFERENCE, C.N_EP[s]

    def acc(split):
        f = R[f"{s}_account"]

        def g(*a):
            eps, rest = a[:m], a[m:]
            parts = [f(*[e[k] for e in eps], *rest) for k in split(len(eps[0]))]
            return tuple(sum(p[i] for p in parts) for i in range(3))
        return g

    class Still:                                                      # leaves the order of the stage code unchanged
        def permutation(self, n):
            return np.arange(n)

        def integers(self, a, b):
            return b - 1

    def ctl(perm):
        f = R.get(f"{s}_control")

        def g(sc, el, rng, par):
            idx, mixed = [i for i in range(len(sc)) if el[i] > 0], list(sc)
            for i, j in zip(idx, perm(rng, len(idx))):
                mixed[i] = sc[idx[j]]
            return f(mixed, el, Still(), par)
        return g if f else None

    def shuffle(rng, n):
        a = list(range(n))
        for k in range(n - 1, 0, -1):
            j = int(rng.integers(0, k + 1))
            a[k], a[j] = a[j], a[k]
        return a

    def acp(order):
        f = R[f"{s}_accept"]
        return lambda y, p, par: f([y[i] for i in order(y)], [p[i] for i in order(y)], par)
    f = R[f"{s}_infer"]
    sets = [
        {},
        {"account": acc(lambda n: [slice(None, None, -1)]), "control": ctl(lambda r, n: np.argsort(r.random(n))),
         "accept": acp(lambda y: range(len(y) - 1, -1, -1)), "infer": lambda X, sd, par: f(X, sd + 12345, par)},
        {"account": acc(lambda n: [slice(0, n // 2), slice(n // 2, n)]), "control": ctl(shuffle),
         "accept": acp(lambda y: sorted(range(len(y)), key=lambda i: y[i])), "infer": lambda X, sd, par: f(X[::-1], sd, par)},
        {"account": acc(lambda n: [slice(i, i + 1) for i in range(n)]), "control": ctl(lambda r, n: r.permutation(n)[::-1]),
         "accept": acp(lambda y: np.random.default_rng(len(y)).permutation(len(y)).tolist()), "infer": lambda X, sd, par: f(10.0 * X, sd, par)}]
    return [{**R, **{f"{s}_{g}": v for g, v in x.items() if v is not None and g in S.STAGES[s]}} for x in sets]


def phase_valid():
    out = []
    for s in S.STAGES:
        for k, F in enumerate(forms(s)):
            for j in range(10):
                out.append({"system": s, "form": k, "setting": j, **{g: C.run_both(F, s, g, j) for g in S.STAGES[s]}})
        print(s, "valid done", flush=True)
    save("set_v.json", out)


def phase_mutate(s):
    assert reference_check(report=False, only=s), "reference evaluator fails its own checks"
    t = time.perf_counter()
    data, ref = reference_studies(s)
    (muts, total), out = generate(s), []
    for i, m in enumerate(muts):
        out.append({**{k: m[k] for k in ("id", "system", "stage", "function", "operator", "site")}, **assess(m, build(m), data, ref), "code": m["code"]})
        if (i + 1) % 50 == 0:
            print(s, i + 1, len(muts), f"{time.perf_counter() - t:.0f}s", flush=True)
    assert all(S.study(s, S.REFERENCE, S.REFERENCE, d, g) == r for g in S.STAGES[s] for d, r in zip(data, ref[g])), "study inputs were modified"
    save(f"set_m_{s}.json", {"generated": total, "mutants": out})
    print(s, "mutants", len(out), "of", total, f"{time.perf_counter() - t:.0f}s", flush=True)


def phase_domain():
    out, cache = [], {}
    for d in D.FAULTS:
        s = d["system"]
        if s not in cache:
            cache[s] = reference_studies(s)
        F, par, geometry = D.make(d)
        data, ref = cache[s]
        row = assess({k: d[k] for k in ("system", "stage", "function")}, F, data, ref, par, geometry) if d["kind"] == "code" else {"status": "setting", **C.run_both(F, s, d["stage"], BASE, par, geometry)}
        if geometry is not None:
            row["geometry"] = C.geometry_warnings(geometry, S.stream(s, "geometry", 2))
        out.append({k: d[k] for k in ("number", "class", "fault", "system", "stage", "kind")} | row)
        print(out[-1], flush=True)
    save("set_d.json", out)


def phase_summary():
    V, table, rule, total = json.loads((RUN / "results/set_v.json").read_text(encoding="utf-8")), [], {}, []
    assert sorted((x["system"], x["form"], x["setting"]) for x in V) == sorted(itertools.product(S.STAGES, range(4), range(10))), "Set V is incomplete"
    keys = ("id", "system", "stage", "function", "operator", "site", "code")
    for s in S.STAGES:
        rec = json.loads((RUN / f"results/set_m_{s}.json").read_text(encoding="utf-8"))
        M, (want, generated) = rec["mutants"], generate(s)
        assert [[m[k] for k in keys] for m in M] == [[m[k] for k in keys] for m in want] and rec["generated"] == generated, "Set M is incomplete"
        mine = [x for x in V if x["system"] == s]
        for g in S.STAGES[s]:
            m = [x for x in M if x["stage"] == g]
            rel, v = [x for x in m if x["status"] == "relevant"], [x[g] for x in mine]
            row = {"system": s, "stage": g, "generated": generated[g], "mutants": len(m), "executions": v[0]["runs"],
                   **{k: sum(x["status"] == k for x in m) for k in ("crash", "timeout", "unresolved", "irrelevant", "relevant")},
                   "p1": sum(bool(x["p1"]) for x in rel), "p2": sum(bool(x["p2"]) for x in rel), "p3": sum(bool(x["p1"] or x["p2"]) for x in rel),
                   "p2_not_p1": sum(bool(x["p2"]) and not x["p1"] for x in rel), "p1_not_p2": sum(bool(x["p1"]) and not x["p2"] for x in rel),
                   "valid": len(v), "alarm_p1": sum(bool(x["p1"]) for x in v), "alarm_p2": sum(bool(x["p2"]) for x in v), "alarm_p3": sum(bool(x["p1"] or x["p2"]) for x in v),
                   "warnings_valid": sum(bool(x["warnings"]) for x in v), "warnings_relevant": sum(bool(x["warnings"]) for x in rel)}
            assert sum(row[k] for k in ("crash", "timeout", "unresolved", "irrelevant", "relevant")) == row["mutants"]
            table.append(row)
        rows = [r for r in table if r["system"] == s]
        hit = {k: sum(any(x[g][k] for g in S.STAGES[s]) for x in mine) for k in ("p1", "p2")}
        total.append({"system": s, **{k: sum(r[k] for r in rows) for k in ("generated", "mutants", "executions", "crash", "timeout", "unresolved", "irrelevant", "relevant", "p1", "p2", "p3", "p2_not_p1", "p1_not_p2")},
                      "valid": len(mine), "alarm_p1": hit["p1"], "alarm_p2": hit["p2"], "alarm_p3": sum(any(x[g]["p1"] or x[g]["p2"] for g in S.STAGES[s]) for x in mine)})
    for g in ("account", "control", "accept", "infer"):
        rows = [r for r in table if r["stage"] == g and r["system"] in ("S3", "S4", "S5")]
        qual = [r for r in rows if r["relevant"] >= 20]
        met = [r["system"] for r in qual if r["p2"] >= 0.8 * r["relevant"] and r["alarm_p2"] <= 2]
        rule[g] = {"qualifying": [r["system"] for r in qual], "met": met, "result": "not assessable" if len(qual) < 2 else "supported" if len(met) >= 2 else "candidate"}
    save("summary.json", {"table": table, "total": total, "rule_E7": rule})
    for r in table + total:
        print(r)
    print(json.dumps(rule, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "reference":
        if (RUN / "freeze.json").is_file():
            frozen_ok()
        sys.exit(0 if reference_check() else 1)
    if cmd == "freeze":
        if (RUN / "freeze.json").exists():
            raise SystemExit("already frozen")
        if not reference_check(report=False):
            raise SystemExit("reference evaluators do not pass; nothing frozen")
        (RUN / "freeze.json").write_text(json.dumps({"frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "files": {p.name: sha(p) for p in FROZEN}}, indent=1) + "\n", encoding="utf-8")
        print("frozen")
    else:
        frozen_ok()
        {"valid": phase_valid, "summary": phase_summary, "domain": phase_domain, "mutate": lambda: phase_mutate(sys.argv[2])}[cmd]()
