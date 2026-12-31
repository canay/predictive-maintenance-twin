"""One machine that runs on a calendar, written from the description in the analysis plan and not from the tested program.

Components follow one another. act[i, k] says whether the policy acts at the (k + 1)-th decision time after the installation of component i.
Both functions return, for every component, the cost and the calendar time from its installation to the next one, and for orders also the time a spare was in stock and the time the machine stood still.
"""
import numba as nb
import numpy as np


@nb.njit(cache=True)
def run_replacement(life, act, step, cost_planned, cost_failure):
    n = life.size
    cost, cycle = np.zeros(n), np.zeros(n)
    clock = 0.0
    for i in range(n):
        installed, fails = clock, clock + life[i]
        k = 0
        while True:
            now = installed + (k + 1) * step
            if now >= fails:                                   # the failure comes before the next decision
                cost[i] = cost_failure
                clock = fails
                break
            if act[i, k]:                                      # planned replacement, takes no time
                cost[i] = cost_planned
                clock = now
                break
            k += 1
        cycle[i] = clock - installed
    return cost, cycle


@nb.njit(cache=True)
def run_ordering(life, act, step, lead, cost_stock, cost_down):
    n = life.size
    cost, cycle, stock, down = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    clock = 0.0
    for i in range(n):
        installed, fails = clock, clock + life[i]
        k = 0
        while True:
            now = installed + (k + 1) * step
            if now >= fails or act[i, k]:                      # a failed component is ordered at the next decision time
                arrives = now + lead
                break
            k += 1
        if arrives <= fails:                                   # the spare waits in stock until the failure
            stock[i] = fails - arrives
            clock = fails
        else:                                                  # the machine stands still until the spare arrives
            down[i] = arrives - fails
            clock = arrives
        cost[i] = cost_stock * stock[i] + cost_down * down[i]
        cycle[i] = clock - installed
    return cost, cycle, stock, down
