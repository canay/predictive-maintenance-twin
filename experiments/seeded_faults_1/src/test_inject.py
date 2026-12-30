"""Unit test of the mutation operators on a toy function that is not part of any evaluator."""
import ast

import inject as I

TOY = """
def toy(a, b):
    total = 0
    for i in range(3):
        if a > i and b:
            total += a * i
        x = 1 if a <= b else 5
    return total / (x + 0.5)
"""
base = ast.unparse(ast.parse(TOY))
got = {}
for site in I.sites(ast.parse(TOY)):
    code = I.mutate(TOY, site)
    assert code != base or site[1] == "constant", site
    if code != base:
        got.setdefault(site[1], set()).add(code)
line = {op: sorted({next(x.strip() for x, y in zip(c.splitlines(), base.splitlines()) if x != y) for c in codes}) for op, codes in got.items()}
expected = {
    "arithmetic": ["return total * (x + 0.5)", "return total / (x - 0.5)", "total += a / i", "total -= a * i"],
    "relational_edge": ["if a >= i and b:", "x = 1 if a < b else 5"],
    "relational_negated": ["if a <= i and b:", "x = 1 if a > b else 5"],
    "condition_negated": ["if not (a > i and b):"],
    "constant": sorted(["total = 1", "total = -1", "for i in range(4):", "for i in range(2):", "for i in range(0):", "x = 2 if a <= b else 5",
                        "x = 0 if a <= b else 5", "x = 1 if a <= b else 6", "x = 1 if a <= b else 4", "x = 1 if a <= b else 0",
                        "return total / (x + 1.5)", "return total / (x + -0.5)", "return total / (x + 0)"]),
    "assignment_removed": ["pass", "pass", "pass"]}
for op, want in expected.items():
    if op == "assignment_removed":
        assert len(got[op]) == 3, got[op]
    else:
        assert line[op] == want, (op, line[op], want)
print("mutation operators: ok", {k: len(v) for k, v in got.items()})
