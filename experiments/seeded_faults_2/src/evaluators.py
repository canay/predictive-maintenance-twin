import math
import numpy as np


def S6_account(life, fix, tau, par):
    H = par["H"]
    failures = 0
    exchanges = 0
    downtime = 0.0

    for e, runs in enumerate(life):
        s = 0.0
        ready = 0.0

        for k, duration in enumerate(runs):
            failure_time = s + duration
            exchange_time = max(s + tau, ready)
            failed = failure_time <= exchange_time
            end = failure_time if failed else exchange_time

            if end > H:
                break

            if failed:
                failures += 1
            else:
                exchanges += 1

            next_start = max(end, ready)
            downtime += min(next_start, H) - end

            if next_start >= H:
                break

            ready = next_start + fix[e][k]
            s = next_start

    cost = (
        par["cc"] * failures
        + par["co"] * exchanges
        + par["cd"] * downtime
    )
    return cost, failures, downtime


def S6_accept(y, p, par):
    n = len(y)
    errors = [abs(p[i] - y[i]) for i in range(n)]

    mae = math.fsum(errors) / n
    mean_target = math.fsum(y) / n
    mae_ok = mae / mean_target <= par["g_mae"]

    outliers = 0
    for i in range(n):
        if errors[i] > par["tol"] * y[i]:
            outliers += 1
    out_ok = outliers / n <= par["g_out"]

    pairs = 0
    concordant = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            if y[i] == y[j]:
                continue

            pairs += 1
            if p[i] == p[j]:
                concordant += 0.5
            elif (y[i] < y[j]) == (p[i] < p[j]):
                concordant += 1.0

    # reading: With no eligible pairs, the concordance share is undefined.
    conc_ok = pairs > 0 and concordant / pairs >= par["g_conc"]

    return bool(mae_ok), bool(out_ok), bool(conc_ok)


def S7_account(u, every, par):
    H = par["H"]
    eta = par["eta"]
    beta = par["beta"]
    rho = par["rho"]
    K = par["K"]

    failures = 0
    repairs = 0
    overhauls = 0

    for episode in u:
        t = 0.0
        v = 0.0
        since_overhaul = 0
        planned_index = 1

        for number in episode:
            if t >= H:
                break

            planned = planned_index * every
            if planned >= H:
                planned = math.inf

            # reading: A zero draw gives an infinite time to failure.
            if number == 0.0:
                x = math.inf
            else:
                x = eta * (
                    (v / eta) ** beta - math.log(number)
                ) ** (1.0 / beta) - v

            failure_time = t + x

            if failure_time <= H and failure_time <= planned:
                t = failure_time
                failures += 1
                since_overhaul += 1

                if since_overhaul == K:
                    overhauls += 1
                    v = 0.0
                    since_overhaul = 0
                else:
                    repairs += 1
                    v += rho * x

                # reading: A coincident planned overhaul remains pending
                # because only the planned branch consumes it.
            elif planned < H:
                t = planned
                overhauls += 1
                v = 0.0
                since_overhaul = 0
                planned_index += 1
            else:
                break

    downtime = par["dr"] * repairs + par["do"] * overhauls
    cost = (
        par["cf"] * failures
        + par["co"] * overhauls
        + par["cd"] * downtime
    )
    return cost, failures, overhauls


def S7_accept(y, p, par):
    n = len(y)
    mean_target = math.fsum(y) / n
    mean_prediction = math.fsum(p) / n
    errors = [p[i] - y[i] for i in range(n)]

    rmse = math.sqrt(math.fsum(error ** 2 for error in errors) / n)
    target_variance = math.fsum(
        (target - mean_target) ** 2 for target in y
    ) / n
    target_sd = math.sqrt(target_variance)

    # reading: A constant target makes the normalized RMSE undefined.
    rsd_ok = (
        min(y) != max(y)
        and target_sd > 0.0
        and rmse / target_sd <= par["g_rsd"]
    )

    mean_error = math.fsum(errors) / n
    bias_ok = abs(mean_error) / mean_target <= par["g_bias"]

    slope_ok = False
    if min(p) != max(p):
        numerator = math.fsum(
            (p[i] - mean_prediction) * (y[i] - mean_target)
            for i in range(n)
        )
        denominator = math.fsum(
            (prediction - mean_prediction) ** 2 for prediction in p
        )
        slope = numerator / denominator
        slope_ok = 1.0 - par["g_slope"] <= slope <= 1.0 + par["g_slope"]

    return bool(rsd_ok), bool(bias_ok), bool(slope_ok)


def S8_account(life, m, par):
    H = par["H"]
    T = par["T"]
    theta = par["theta"]

    visits = 0
    failures = 0
    replaced = 0
    waiting = 0.0

    for episode in life:
        n = len(episode)
        installed = [0.0] * n
        indices = [0] * n
        failure_times = [episode[i][0] for i in range(n)]
        last_visit = 0.0

        # Each visit consumes a full interval T or at least one lifetime.
        visit_bound = math.ceil(H / T) + sum(
            len(trace) for trace in episode
        ) + 1

        for _ in range(visit_bound):
            threshold_time = sorted(failure_times)[m - 1]
            visit = min(threshold_time, last_visit + T)

            if visit > H:
                for i in range(n):
                    if failure_times[i] <= H:
                        failures += 1
                        waiting += H - failure_times[i]
                break

            visits += 1
            for i in range(n):
                failed = failure_times[i] <= visit
                age = visit - installed[i]

                if failed:
                    failures += 1
                    waiting += visit - failure_times[i]

                if failed or age >= theta:
                    replaced += 1
                    indices[i] += 1
                    installed[i] = visit
                    failure_times[i] = visit + episode[i][indices[i]]

            last_visit = visit
            if last_visit >= H:
                break

    cost = (
        par["cs"] * visits
        + par["cu"] * replaced
        + par["cf"] * failures
        + par["cl"] * waiting
    )
    return cost, failures, replaced


def S8_predict(state, par):
    eta = par["eta"]
    beta = par["beta"]
    T = par["T"]
    w = par["w"]

    probabilities = []
    for age in state:
        exponent = (age / eta) ** beta - ((age + T) / eta) ** beta
        probabilities.append(-math.expm1(exponent))

    probabilities.sort()
    largest = probabilities[-1]
    other_mean = math.fsum(probabilities[:-1]) / (len(probabilities) - 1)

    return w * largest + (1.0 - w) * other_mean


def S8_accept(y, p, par):
    n = len(y)
    target_range = max(y) - min(y)
    errors = [abs(p[i] - y[i]) for i in range(n)]

    rmse = math.sqrt(math.fsum(error ** 2 for error in errors) / n)
    max_error = max(errors)

    # reading: A zero target range makes both normalized errors and
    # the Pearson correlation undefined.
    if target_range == 0.0:
        return False, False, False

    nrmse_ok = rmse / target_range <= par["g_nrmse"]
    max_ok = max_error / target_range <= par["g_max"]

    corr_ok = False
    if min(p) != max(p):
        mean_target = math.fsum(y) / n
        mean_prediction = math.fsum(p) / n

        cross_sum = math.fsum(
            (y[i] - mean_target) * (p[i] - mean_prediction)
            for i in range(n)
        )
        target_sum = math.fsum(
            (target - mean_target) ** 2 for target in y
        )
        prediction_sum = math.fsum(
            (prediction - mean_prediction) ** 2 for prediction in p
        )
        correlation = cross_sum / math.sqrt(target_sum * prediction_sum)
        corr_ok = correlation >= par["g_corr"]

    return bool(nrmse_ok), bool(max_ok), bool(corr_ok)
