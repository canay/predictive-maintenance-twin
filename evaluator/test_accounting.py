"""Tests of the renewal rule and the mode-aware rule. They verify the program and cannot show which rule is right; see validate_rule.py. Run: python test_accounting.py (or pytest)."""
import itertools
import random
from fractions import Fraction as F

from accounting import WEAR_RELATED, account, break_even_share, mode_aware_from_renewal, cost_rate

MODES = ("TWF", "OSF", "HDF", "PWF", "RNF")
EXAMPLE = [(40, "HDF", 30), (10, "HDF", None), (45, "TWF", 30), (20, "PWF", None), (42, "OSF", 30)]    # one machine with five tools, Table 1


def test_hand_scored_cases():
    """Mechanism check: every mode, action or none, lead 0, 1 and long; expected values are written out here."""
    for ratio, mode, (a, acted) in itertools.product((5, 10, 20), MODES, ((None, 0), (20, 0), (19, 1), (3, 1))):
        k = F(ratio) + F(1, 2)
        saved = acted and mode in ("TWF", "OSF")
        assert account([(20, mode, a)], ratio, "mode-aware")[:3] == (acted * F(11, 10) + (0 if saved else k), a if saved else 20, 0 if saved else 1)
        assert account([(20, mode, a)], ratio, "renewal")[:3] == ((F(11, 10), a, 0) if acted else (k, 20, 1))


def test_example_of_the_article():
    machine = 3 * F(11, 10) + 2 * F(21, 2)                             # three replacements and two failures in 120 cycles
    assert account(EXAMPLE, 10, "renewal")[:2] == (machine, 120)
    assert account(EXAMPLE, 10, "mode-aware")[:2] == (machine + F(21, 2), 130)     # the first overheating and its ten cycles are entered twice


def test_mode_aware_rule_follows_shocks():
    e = [(30, m, 10) for m in MODES]
    assert account(e, 10, "mode-aware")[3] == {"TWF": 1, "OSF": 1, "HDF": 0, "PWF": 0, "RNF": 0}
    assert all(v == 1 for v in account(e, 10, "renewal")[3].values())


def test_rules_agree_without_actions_before_shocks():
    e = [(30, "TWF", 12), (25, "OSF", 9), (18, "HDF", None), (40, "PWF", None)]
    assert account(e, 10, "renewal")[:3] == account(e, 10, "mode-aware")[:3]


def test_closed_form():
    rng = random.Random(20261229)
    for _ in range(2000):
        e = [(life := rng.randint(2, 60), rng.choice(MODES), rng.choice([None, rng.randint(1, life - 1)])) for _ in range(rng.randint(1, 30))]
        for ratio in (5, 10, 20):
            assert mode_aware_from_renewal(e, ratio) == cost_rate(e, ratio, "mode-aware")


def test_break_even_share():
    """Around the share of Eq. (4) the mode-aware gain from dropping every second action changes its sign; the renewal rule sees a loss on both sides."""
    life, lead, n = 40, 8, 400
    for ratio in (5, 10, 20):
        limit = break_even_share(ratio, F(lead, life))
        for wear_related, gain in ((int(limit * n) - 8, True), (int(limit * n) + 8, False)):
            act = [(life, "TWF" if i < wear_related else "HDF", life - lead) for i in range(n)]
            half = [(t, m, a if i % 2 else None) for i, (t, m, a) in enumerate(act)]
            assert (cost_rate(half, ratio, "mode-aware") < cost_rate(act, ratio, "mode-aware")) == gain
            assert cost_rate(half, ratio, "renewal") > cost_rate(act, ratio, "renewal")


if __name__ == "__main__":
    assert WEAR_RELATED == ("TWF", "OSF")
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
