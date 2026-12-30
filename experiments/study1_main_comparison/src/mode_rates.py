"""Failure rates of TWF and OSF per operating cycle against the row rates of AI4I, for a new tool after every failure and for a tool that stays after a shock.

    python mode_rates.py             results/mode_rates.json

The exact rates follow from the life distributions of exact.py. A plain simulation that uses only the table and the failure rules checks them.
Added on 30 December 2026 after the other analyses, to explain the low OSF ratio of the calibration.
"""
import json

import numpy as np

import exact as X
import table_order as O

KINDS = (("every failure", "new_tool"), ("TWF or OSF", "tool_stays"))


def exact_rates(df, w, tools):
    out = {}
    for kind, name in KINDS:
        cycles = twf = osf = 0.0
        for a, t in zip(w, tools):
            here = O.presence(t, kind)
            limit_not_reached = np.r_[t.U[0], np.divide(t.U[1:], t.U[:-1], out=np.zeros(len(t.n) - 1), where=t.U[:-1] > 0)]
            cycles += a * here.sum()
            twf += a * (here * (1 - limit_not_reached)).sum()
            osf += a * (here * limit_not_reached * t.o).sum()
        out[name] = {"TWF": float(twf / cycles), "OSF": float(osf / cycles)}
    return out


def simulated_rates(df, machines=4000, cycles=1500, burn=300, seed=30122026):
    torque, speed = df["Torque [Nm]"].to_numpy(float), df["Rotational speed [rpm]"].to_numpy(float)
    d_temp = (df["Process temperature [K]"] - df["Air temperature [K]"]).to_numpy(float)
    power = torque * speed * 2 * np.pi / 60
    shock_row = ((d_temp < 8.6) & (speed < 1380)) | (power < 3500) | (power > 9000)
    share = np.array([(df["Type"] == t).mean() for t in "LMH"])
    step, limit = np.array([2.0, 3.0, 5.0]), np.array([11000.0, 12000.0, 13000.0])
    rng, out = np.random.default_rng(seed), {}
    for _, name in KINDS:
        kind, wear_limit, wear, count = rng.choice(3, machines, p=share), rng.uniform(200, 240, machines), np.zeros(machines), np.zeros(3)
        for n in range(cycles):
            row = rng.integers(0, len(df), machines)
            wear += step[kind]
            twf = wear >= wear_limit
            osf = ~twf & (wear * torque[row] > limit[kind])
            shock = ~twf & ~osf & (shock_row[row] | (rng.random(machines) < 0.001))
            if n >= burn:
                count += twf.sum(), osf.sum(), shock.sum()
            new = twf | osf | (shock if name == "new_tool" else False)
            kind = np.where(new, rng.choice(3, machines, p=share), kind)
            wear_limit, wear = np.where(new, rng.uniform(200, 240, machines), wear_limit), np.where(new, 0.0, wear)
        rate = count / (machines * (cycles - burn))
        out[name] = {"TWF": float(rate[0]), "OSF": float(rate[1]), "share_wear_failures": float(rate[:2].sum() / rate.sum())}
    return out


def main():
    df, p, src = X.R.context()
    tools, w = [X.Tool(i, src) for i in range(3)], p["type_probs"]
    row = {m: float(df[m].mean()) for m in ("TWF", "OSF")}
    e, s = exact_rates(df, w, tools), simulated_rates(df)
    ratio = {k: {m: e[k][m] / row[m] for m in row} for k in e}
    check = {k: {m: s[k][m] / row[m] for m in row} for k in s}
    assert all(abs(ratio[k][m] / check[k][m] - 1) < 0.03 for k in ratio for m in row), (ratio, check)
    out = {"ai4i_row_rate": row, "exact_rate_per_cycle": e, "ratio_to_ai4i": ratio, "simulation": s, "ratio_to_ai4i_simulated": check}
    (X.RUN / "results/mode_rates.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
