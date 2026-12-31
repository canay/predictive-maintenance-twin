"""The two accounting rules of the article, in one readable file.

An episode is the history of one tool: its life T (cycles until the failure that would happen without action) and the failure mode. A policy acts at
most once, after `a` complete cycles (a = None: never). An action counts only if it comes before the last cycle.

renewal rule     the account of a tool closes when the tool leaves the machine, by replacement or failure. This rule gives the long-run cost per
                 cycle if every failure brings a new tool.
mode-aware rule  the account of a replaced tool stays open if a failure that does not depend on tool wear would have come next. This rule is wrong:
                 the failure is counted again in the account of the next tool. Older result files call it `corrected` and the renewal rule `original`.
"""
from fractions import Fraction

WEAR_RELATED = ("TWF", "OSF")
PREVENTIVE, DOWNTIME, PREVENTIVE_DOWN, CORRECTIVE_DOWN = Fraction(1), Fraction(1, 20), 2, 10


def account(episodes, ratio, rule):
    """Cost, operating cycles, failures and closed accounts by mode of a list of (life, mode, cycles before the action or None)."""
    if rule not in ("renewal", "mode-aware"):
        raise ValueError(rule)
    action = PREVENTIVE + DOWNTIME * PREVENTIVE_DOWN
    failure = Fraction(ratio) + DOWNTIME * CORRECTIVE_DOWN
    cost, cycles, failures, closed = Fraction(0), 0, 0, {}
    for life, mode, a in episodes:
        acted = a is not None and a < life
        ends = acted and (rule == "renewal" or mode in WEAR_RELATED)
        cost += action * acted + failure * (not ends)
        cycles += a if ends else life
        failures += not ends
        closed[mode] = closed.get(mode, 0) + ends
    return cost, cycles, failures, closed


def cost_rate(episodes, ratio, rule):
    cost, cycles, _, _ = account(episodes, ratio, rule)
    return cost / cycles


def mode_aware_from_renewal(episodes, ratio):
    """Eq. (7) of the article: the mode-aware rate from the renewal totals, the added failures, and the cycles that lead to them."""
    cost, cycles, _, _ = account(episodes, ratio, "renewal")
    added = [(life, a) for life, mode, a in episodes if a is not None and a < life and mode not in WEAR_RELATED]
    failure = Fraction(ratio) + DOWNTIME * CORRECTIVE_DOWN
    return (cost + len(added) * failure) / (cycles + sum(life - a for life, a in added))


def break_even_share(ratio, lead_over_life):
    """Eq. (8) of the article: share of actions before a wear-related failure below which the mode-aware rule favors removing actions."""
    p, k = PREVENTIVE + DOWNTIME * PREVENTIVE_DOWN, Fraction(ratio) + DOWNTIME * CORRECTIVE_DOWN
    return (p / k) / (1 - Fraction(lead_over_life))
