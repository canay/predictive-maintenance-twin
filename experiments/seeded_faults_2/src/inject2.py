"""Second seeded-fault experiment (N12), random cases for the first one (N11) and graded faults of the control check (N13).

    python inject2.py agree       evaluators against the separate programs on 10,000 random inputs; share of decisions
    python inject2.py freeze      hash of all files; possible once; no edit afterwards
    python inject2.py valid       false alarms on 40 valid evaluators per system
    python inject2.py mutate S6   all mechanical faults of one system
    python inject2.py first       N11: the 178 relevant accounting faults of the first experiment
    python inject2.py graded      N13: shuffles that leave a share of the scores in place
    python inject2.py summary     counts and reading rule
"""
import hashlib
import importlib.util
import inspect
import ast
import json
import math
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np

import checks2 as C
import systems2 as S

warnings.filterwarnings("ignore")
np.seterr(all="ignore")
RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[1]
FIRST = ROOT / "experiments/seeded_faults_1"
FROZEN = [RUN / "SPEC.md"] + [RUN / f"src/{n}.py" for n in ("evaluators", "systems2", "checks2", "inject2")]
LOCK = None                                         # the local lock check is not part of the archive
N_STUDY, N_INPUT, MIN_CHANGE, TIME_LIMIT = 200, 10000, 10, 600.0
NAMES = ("E", "E+", "C1", "C2")


def first_suite():
    """Modules of the first experiment; its `sites`, `mutate` and `same` define the faults here as well."""
    sys.path.insert(0, str(FIRST / "src"))
    import checks
    import systems
    spec = importlib.util.spec_from_file_location("inject_v1", FIRST / "src/inject.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m, checks, systems


I1, C1M, S1M = first_suite()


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


# ---------------------------------------------------------------- agreement before the freeze

def phase_agree(n=N_INPUT):
    out, ok = {}, True
    for s in S.SYSTEMS:
        for g in S.STAGES:
            for fn in S.FUNCS[(s, g)]:
                rng, bad, first = S.stream(s, "agree", S.STAGES.index(g), len(fn)), 0, None
                for _ in range(n):
                    args = S.random_input(s, fn, rng)
                    a, b = S.REFERENCE[fn](*args), S.expected(s, fn, args)
                    a, b = np.atleast_1d(np.asarray(a, float)), np.atleast_1d(np.asarray(b, float))
                    if a.shape != b.shape or np.any(np.abs(a - b) > 1e-9 * np.maximum(1, np.abs(b))):
                        bad += 1
                        first = first or [a.tolist(), b.tolist()]
                out[fn] = {"inputs": n, "differences": bad, "first": first}
                ok &= bad == 0
        d = [S.build_study(s, k) for k in range(60)]
        acc = [S.study(s, S.REFERENCE, x, "account") for x in d]
        acp = np.array([S.study(s, S.REFERENCE, x, "accept") for x in d])
        out[f"{s}_studies"] = {"significant": float(np.mean([x[1] for x in acc])), "positive": float(np.mean([x[0] > 0 for x in acc])), "accepted_by_gate": [round(float(acp[:, [i, i + 3, i + 6]].mean()), 2) for i in range(3)],
                               "above_level": round(float(acp[:, 9:].mean()), 2) if s == "S8" else None}
        for g in S.STAGES:
            r = C.run_all(S.REFERENCE, s, g)
            out[f"{s}_{g}_reference"] = r
            ok &= not any(r[k] for k in NAMES)
    for k, v in out.items():
        print(k, v)
    save("agreement.json", out)
    return ok


# ---------------------------------------------------------------- valid evaluators

def forms(s):
    f, h, m = S.REFERENCE[f"{s}_account"], S.REFERENCE[f"{s}_accept"], S.N_EP[s]

    def acc(split):
        def g(*a):
            eps, rest = a[:m], a[m:]
            parts = [f(*[e[k] for e in eps], *rest) for k in split(len(eps[0]))]
            parts = [p for p, k in zip(parts, split(len(eps[0])))]
            return tuple(sum(p[i] for p in parts) for i in range(3))
        return g

    def acp(order):
        return lambda y, p, par: h([y[i] for i in order(y)], [p[i] for i in order(y)], par)

    def pre(change):
        q = S.REFERENCE["S8_predict"]
        return lambda st, par: q(change(st), par)
    sets = [{}, {"account": acc(lambda n: [slice(None, None, -1)]), "accept": acp(lambda y: range(len(y) - 1, -1, -1)), "predict": pre(lambda a: a[::-1])},
            {"account": acc(lambda n: [slice(0, n // 2), slice(n // 2, n)] if n > 1 else [slice(0, 1)]), "accept": acp(lambda y: sorted(range(len(y)), key=lambda i: y[i])), "predict": pre(sorted)},
            {"account": acc(lambda n: [slice(i, i + 1) for i in range(n)]), "accept": acp(lambda y: np.random.default_rng(len(y)).permutation(len(y)).tolist()), "predict": pre(lambda a: a[2:] + a[:2])}]
    return [{**S.REFERENCE, **{f"{s}_{g}": v for g, v in x.items() if f"{s}_{g}" in S.REFERENCE}} for x in sets]


def phase_valid():
    out = []
    for s in S.SYSTEMS:
        for k, F in enumerate(forms(s)):
            for j in range(10):
                out.append({"system": s, "form": k, "setting": j, **{g: C.run_all(F, s, g, j) for g in S.STAGES}})
        print(s, "valid done", {n: sum(any(x[g][n] for g in S.STAGES) for x in out if x["system"] == s) for n in NAMES}, flush=True)
    save("valid.json", out)


# ---------------------------------------------------------------- mechanical faults

def generate(s):
    out = []
    for stage in S.STAGES:
        for fn in S.FUNCS[(s, stage)]:
            src = inspect.getsource(S.REFERENCE[fn])
            base, seen = ast.unparse(ast.parse(src)), set()
            for site in I1.sites(ast.parse(src)):
                code = I1.mutate(src, site)
                if code != base and code not in seen:
                    seen.add(code)
                    out.append({"system": s, "stage": stage, "function": fn, "operator": site[1], "site": list(site), "code": code})
    for i, m in enumerate(out):
        m["id"] = f"{s}-M{i:03d}"
    return out


def build(m):
    space = {"math": math, "np": np}
    exec(compile(m["code"], m["id"], "exec"), space)
    return {**S.REFERENCE, m["function"]: space[m["function"]]}


def agrees(F, s, fn, stage):
    rng = S.stream(s, "input", S.STAGES.index(stage), len(fn))
    for _ in range(N_INPUT):
        args = S.random_input(s, fn, rng)
        want = S.REFERENCE[fn](*args)
        try:
            got = F[fn](*args)
        except S.EvaluatorError:
            return False
        if not I1.same(got, want):
            return False
    return True


def assess(m, data, ref):
    s, g, t, changed = m["system"], m["stage"], time.perf_counter(), 0
    F = build(m)
    marked = S.guard(F)
    for d, r in zip(data, ref[g]):
        try:
            changed += S.study(s, marked, d, g) != r
        except S.EvaluatorError as e:
            return {"status": "crash", "error": str(e)}
        if time.perf_counter() - t > TIME_LIMIT:
            return {"status": "timeout"}
    status = "unresolved" if agrees(marked, s, m["function"], g) else "relevant" if changed >= MIN_CHANGE else "irrelevant"
    return {"status": status, "changed_studies": int(changed), **C.run_all(F, s, g)}


def phase_mutate(s, part=0, parts=1):
    t = time.perf_counter()
    data = [S.build_study(s, k) for k in range(N_STUDY)]
    ref = {g: [S.study(s, S.REFERENCE, d, g) for d in data] for g in S.STAGES}
    muts, out = generate(s), []
    for i, m in enumerate(muts):
        if i % parts != part:
            continue
        out.append({**{k: m[k] for k in ("id", "system", "stage", "function", "operator", "site")}, **assess(m, data, ref), "code": m["code"]})
        if len(out) % 20 == 0:
            print(s, part, len(out), f"of about {len(muts) // parts} {time.perf_counter() - t:.0f}s", flush=True)
    assert all(S.study(s, S.REFERENCE, d, g) == r for g in S.STAGES for d, r in zip(data, ref[g])), "study inputs were modified"
    save(f"faults_{s}_{part}of{parts}.json", {"generated": len(muts), "faults": out})
    print(s, part, "faults", len(out), f"{time.perf_counter() - t:.0f}s", flush=True)


# ---------------------------------------------------------------- N11

def phase_first():
    runs, rows = {"S1": 60, "S2": 48, "S3": 48, "S4": 53, "S5": 54}, []
    table = json.loads((FIRST / "results/summary.json").read_text(encoding="utf-8"))["table"]
    for s in S1M.STAGES:
        assert runs[s] == next(r["executions"] for r in table if r["system"] == s and r["stage"] == "account")
        M = [m for m in json.loads((FIRST / f"results/set_m_{s}.json").read_text(encoding="utf-8"))["mutants"] if m["stage"] == "account" and m["status"] == "relevant"]
        fn, rng, cases = f"{s}_account", np.random.default_rng([2711400000, int(s[1])]), []
        par = S1M.setting(s, 10)
        for _ in range(200 * runs[s]):
            args = S1M.account_args(s, rng, par, n=1)[int(rng.integers(2))]
            cases.append((args, S1M.REFERENCE[fn](*args)))
        for m in M:
            F, hit = I1.build(m)[fn], np.zeros(200, bool)
            for r in range(200):
                for args, want in cases[r * runs[s]:(r + 1) * runs[s]]:
                    try:
                        ok = C1M.within(F(*args), want, True)
                    except Exception:                                  # noqa: BLE001  an error is a finding
                        ok = False
                    if not ok:
                        hit[r] = True
                        break
            rows.append({"id": m["id"], "system": s, "random": hit.astype(int).tolist(), "hand_scored": bool(m["p2"]), "established": bool(m["p1"])})
        q = [x for x in rows if x["system"] == s]
        print(s, len(q), "hand-scored", sum(x["hand_scored"] for x in q), "established", sum(x["established"] for x in q), "random", float(np.median(np.sum([x["random"] for x in q], axis=0))), flush=True)
    hits = np.array([x["random"] for x in rows])
    total = hits.sum(axis=0)
    hand = np.array([x["hand_scored"] for x in rows])
    save("first_random_cases.json", {"faults": len(rows), "hand_scored": int(hand.sum()), "established": sum(x["established"] for x in rows), "median": float(np.median(total)), "range": [int(total.min()), int(total.max())],
                                     "by_system": {s: float(np.median(hits[[x["system"] == s for x in rows]].sum(axis=0))) for s in S1M.STAGES},
                                     "missed_by_hand_found_by_random_median": float(np.median(hits[~hand].sum(axis=0))), "found_by_hand_missed_by_random_median": float(np.median((~hits[hand].astype(bool)).sum(axis=0))),
                                     "never_found": [x["id"] for x, h in zip(rows, hits) if not h.any()], "rows": rows})
    print("all", len(rows), "median", np.median(total), "range", total.min(), total.max(), "hand-scored", hand.sum())


# ---------------------------------------------------------------- N13

class Still:
    """Leaves the order of the control code unchanged, so that the wrapper alone decides about the shuffle."""

    def permutation(self, n):
        return np.arange(n)

    def integers(self, a, b):
        return b - 1


def linked(s, kind, level):
    """Control construction in which a share of the scores stays in place or the shuffle is limited to blocks."""
    f = S1M.REFERENCE[f"{s}_control"]

    def g(sc, el, rng, par):
        idx, mixed = [i for i in range(len(sc)) if el[i] > 0], list(sc)
        n = len(idx)
        if kind == "share":
            free = np.flatnonzero(rng.random(n) >= level)
            groups = [free]
        else:
            groups = [np.arange(a, min(a + level, n)) for a in range(0, n, level)]
        for q in groups:
            for a, b in zip(q, q[rng.permutation(len(q))]):
                mixed[idx[a]] = sc[idx[b]]
        return f(mixed, el, Still(), par)
    return g


def moves(s, fn, rng, par, n):
    k = 0
    for _ in range(n):
        scores, eligible = 0.5 * rng.random(60), np.zeros(60, int)
        eligible[rng.permutation(60)[:50]] = 1
        top = int(rng.choice(np.flatnonzero(eligible)))
        scores[top] = 1.0
        k += fn(scores.tolist(), eligible.tolist(), rng, par)[C1M.WINNER[s]] != top
    return k


def phase_graded():
    out = []
    for s in ("S1", "S2", "S4", "S5"):
        par = S1M.setting(s, 10)

        def effect(fn, rng):
            d = []
            for _ in range(4000):
                sc, el, val = S1M.control_args(s, rng, par)
                d.append(np.mean([val[i] for i in S1M.treatment_choice(s, sc, el, par)]) - np.mean([val[i] for i in fn(sc, el, rng, par)]))
            return float(np.mean(d))
        full = effect(linked(s, "share", 0.0), np.random.default_rng([2711500000, int(s[1]), 0]))
        grades = [("share", v) for v in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)] + [("block", v) for v in (2, 4, 8, 16)]
        for c, (kind, level) in enumerate(grades):
            fn, rng = linked(s, kind, level), np.random.default_rng([2711500000, int(s[1]), 1, c])
            old = sum(moves(s, fn, rng, par, 40) < 30 for _ in range(200))
            new = sum(moves(s, fn, rng, par, 200) < 190 for _ in range(200))
            lost = 1 - effect(fn, np.random.default_rng([2711500000, int(s[1]), 2, c])) / full
            out.append({"system": s, "kind": kind, "level": level, "first_version": old / 200, "improved": new / 200, "effect_lost": lost})
        print(s, [(x["kind"], x["level"], x["first_version"], x["improved"], round(x["effect_lost"], 2)) for x in out if x["system"] == s], flush=True)
    alarms = {}
    for s in ("S1", "S2", "S4", "S5"):
        a = 0
        for k, F in enumerate(I1.forms(s)):
            for j in range(10):
                a += moves(s, F[f"{s}_control"], np.random.default_rng([2711500000, int(s[1]), 3, k, j]), S1M.setting(s, j), 200) < 190
        alarms[s] = int(a)
    print("alarms of the improved check on 40 valid controls", alarms)
    save("graded.json", {"rows": out, "alarms_improved": alarms})


# ---------------------------------------------------------------- summary

def phase_summary():
    V, table = json.loads((RUN / "results/valid.json").read_text(encoding="utf-8")), []
    assert len(V) == 120
    for s in S.SYSTEMS:
        M = [m for f in sorted((RUN / "results").glob(f"faults_{s}_*of*.json")) for m in json.loads(f.read_text(encoding="utf-8"))["faults"]]
        want = generate(s)
        assert sorted(m["id"] for m in M) == sorted(m["id"] for m in want) and {m["id"]: m["code"] for m in M} == {m["id"]: m["code"] for m in want}, "faults are incomplete"
        for g in S.STAGES:
            m = [x for x in M if x["stage"] == g]
            rel, v = [x for x in m if x["status"] == "relevant"], [x[g] for x in V if x["system"] == s]
            row = {"system": s, "stage": g, "faults": len(m), "executions": v[0]["runs"], "executions_C1": v[0]["runs_C1"], **{k: sum(x["status"] == k for x in m) for k in ("crash", "timeout", "unresolved", "irrelevant", "relevant")}}
            for n in NAMES:
                row[n], row[f"alarm_{n}"] = sum(bool(x[n]) for x in rel), sum(bool(x[n]) for x in v)
            row["C2_not_E+"], row["E+_not_C2"] = sum(bool(x["C2"]) and not x["E+"] for x in rel), sum(bool(x["E+"]) and not x["C2"] for x in rel)
            row["C2_or_E"], row["missed_C2"] = sum(bool(x["C2"] or x["E"]) for x in rel), [x["id"] for x in rel if not x["C2"]]
            table.append(row)
            print({k: v for k, v in row.items() if k != "missed_C2"}, row["missed_C2"][:12])
    rule = {}
    for g in S.STAGES:
        for n in ("C1", "C2", "E", "E+"):
            q = [r for r in table if r["stage"] == g and r["relevant"] >= 20]
            met = [r["system"] for r in q if r[n] >= 0.8 * r["relevant"] and r[f"alarm_{n}"] <= 2]
            rule[f"{g}|{n}"] = {"qualifying": [r["system"] for r in q], "met": met, "result": "not assessable" if len(q) < 2 else "supported" if len(met) >= 2 else "candidate"}
    save("summary.json", {"table": table, "rule": rule})
    print(json.dumps(rule))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "agree":
        if (RUN / "freeze.json").exists():
            frozen_ok()
        sys.exit(0 if phase_agree(int(sys.argv[2]) if len(sys.argv) > 2 else N_INPUT) else 1)
    if cmd == "freeze":
        if (RUN / "freeze.json").exists():
            raise SystemExit("already frozen")
        (RUN / "freeze.json").write_text(json.dumps({"frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "files": {p.name: sha(p) for p in FROZEN}}, indent=1) + "\n", encoding="utf-8")
        print("frozen")
        sys.exit(0)
    frozen_ok()
    if cmd == "mutate":
        phase_mutate(sys.argv[2], *(int(x) for x in sys.argv[3:5]))
    else:
        {"valid": phase_valid, "first": phase_first, "graded": phase_graded, "summary": phase_summary}[cmd]()
