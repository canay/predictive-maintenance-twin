"""Third program for the running machine. Another programmer (named in Section S14 of the supplement) wrote it from two passages of the article of Koutas and Straub (2026)
(Section 2, decision settings; Section 3.3, ordering policies) and the signatures below, without access to any file. The code is unchanged.

Its assumptions, translated: lives are finite and not negative, step > 0 and lead >= 0; every component has a row in act, and decisions after the end of the row are False;
a failure at a decision time causes the forced order at the same time if there is no order; replacements are instantaneous, and the decision times of the next component start from zero.
"""


def replacement(lives, act, step, cost_planned, cost_failure):
    total_cost = 0
    calendar = 0
    worked = 0

    for i, life in enumerate(lives):
        row = act[i]
        duration = life
        cost = cost_failure

        for k in range(len(row)):
            age = (k + 1) * step

            # Failure takes precedence over a simultaneous decision.
            if age >= life:
                break

            if row[k]:
                duration = age
                cost = cost_planned
                break

        total_cost += cost
        calendar += duration
        worked += duration

    return total_cost, calendar, worked


def ordering(lives, act, step, lead, cost_stock, cost_down):
    total_cost = 0
    calendar = 0
    worked = 0

    for i, life in enumerate(lives):
        row = act[i]
        k = 0

        while True:
            age = (k + 1) * step

            # A failed component forces an order at this decision.
            if age >= life:
                order_age = age
                break

            if k < len(row) and row[k]:
                order_age = age
                break

            k += 1

        arrival_age = order_age + lead
        worked += life

        if arrival_age <= life:
            # The spare waits in stock until failure.
            total_cost += (life - arrival_age) * cost_stock
            calendar += life
        else:
            # The machine waits for the spare after failure.
            total_cost += (arrival_age - life) * cost_down
            calendar += arrival_age

    return total_cost, calendar, worked
