"""What the AI4I table itself does after a failure, and the tool wear that each kind of machine produces.

    python table_order.py            results/table_order.json
"""
import json

import numpy as np

import exact as X


def stays_all(t, m, k):
    """One tool that is kept after every failure except TWF, as in the table: cost and cycles until it is replaced or fails by TWF."""
    here, c, d = 1.0, 0.0, 0.0
    for n in range(1, len(t.n) + 1):
        i, before = n - 1, 1.0 if n == 1 else t.U[n - 2]
        u = t.U[i] / before if before > 0 else 0.0
        d += here
        other = u * (t.o[i] + t.g[i])
        c += here * k * ((1 - u) + other)
        fine = u * t.s[i]
        if n >= m:
            c += here * fine * X.P
            here *= other
        else:
            here *= other + fine
    assert here < 1e-12
    return c, d


def presence(t, kind):
    """Probability that a tool is in the machine in cycle n without preventive replacement."""
    if kind == "every failure":
        return t.S[:-1]
    out, here = [], 1.0
    for i in range(len(t.n)):
        out.append(here)
        u = t.U[i] / (t.U[i - 1] if i else 1.0) if (t.U[i - 1] if i else 1.0) > 0 else 0.0
        here *= u * ((1 - t.o[i]) if kind == "TWF or OSF" else 1.0)
    return np.array(out)


def main():
    df, p, src = X.R.context()
    tools, w = [X.Tool(i, src) for i in range(3)], p["type_probs"]
    wear, inc = df["Tool wear [min]"].to_numpy(float), np.array([{"L": 2, "M": 3, "H": 5}[t] for t in df["Type"]])
    step = np.diff(wear)
    out = {"rows": len(df), "steps_by_increment": int((step == inc[:-1]).sum()), "resets": int((step < 0).sum()), "wear_before_reset": [float(wear[:-1][step < 0].min()), float(wear[:-1][step < 0].max())],
           "mean_wear": float(wear.mean()), "after_failure": {}}
    assert out["steps_by_increment"] + out["resets"] == len(step) and (wear[1:][step < 0] == 0).all()
    for m in ("TWF", "OSF", "HDF", "PWF", "RNF"):
        i = np.flatnonzero(df[m].to_numpy(bool)[:-1])
        out["after_failure"][m] = [len(i), int((step[i] == inc[i]).sum())]
    h = np.flatnonzero(df["HDF"].to_numpy(bool))
    out["hdf_rows"] = [int(h[0]) + 1, int(h[-1]) + 1, float(np.mean(np.diff(h) < 100))]
    dT = (df["Process temperature [K]"] - df["Air temperature [K]"]).to_numpy()
    out["lag1"] = {a: float(np.corrcoef(v[:-1], v[1:])[0, 1]) for a, v in (("temperature_difference", dT), ("torque", df["Torque [Nm]"].to_numpy(float)), ("speed", df["Rotational speed [rpm]"].to_numpy(float)))}
    grid = np.arange(0, 254)
    ref = np.searchsorted(np.sort(wear), grid, side="right") / len(wear)
    out["wear"] = {}
    for kind in ("every failure", "TWF or OSF", "TWF"):
        q = [(a * presence(t, kind), t.n * t.inc) for a, t in zip(w, tools)]
        mass = sum(a.sum() for a, _ in q)
        mean = sum((a * b).sum() for a, b in q) / mass
        cdf = np.array([sum(a[b <= g].sum() for a, b in q) for g in grid]) / mass
        wear_fail = shock = 0.0
        for a, t in zip(w, tools):
            here = presence(t, kind)
            u = np.r_[t.U[0], np.divide(t.U[1:], t.U[:-1], out=np.zeros(len(t.n) - 1), where=t.U[:-1] > 0)]
            wear_fail += a * (here * (1 - u + u * t.o)).sum()
            shock += a * (here * u * t.g).sum()
        out["wear"][kind] = {"mean": float(mean), "ks": float(np.abs(cdf - ref).max()), "share_wear_failures": float(wear_fail / (wear_fail + shock))}
    out["table_machine"] = {}
    e = json.loads((X.RUN / "results/exact.json").read_text(encoding="utf-8"))
    for r in X.RATIOS:
        k = X.K[r]
        tab = [np.array([stays_all(t, m, k) for m in range(1, len(t.n) + 1)]) for t in tools]
        rho = 9.0
        while True:
            m = [int(np.argmin(a[:, 0] - rho * a[:, 1])) for a in tab]
            new = sum(q * a[i, 0] for q, a, i in zip(w, tab, m)) / sum(q * a[i, 1] for q, a, i in zip(w, tab, m))
            if new >= rho - 1e-15:
                break
            rho = new
        cost = lambda ages: sum(q * a[i - 1, 0] for q, a, i in zip(w, tab, ages)) / sum(q * a[i - 1, 1] for q, a, i in zip(w, tab, ages))  # noqa: E731, B023
        out["table_machine"][str(r)] = {"least_cost": rho, "ages": [i + 1 for i in m], "wear": [float((i + 1) * t.inc) for i, t in zip(m, tools)],
                                        "loss_of_renewal_ages": 100 * (cost(e[str(r)]["renewal"]["ages"]) / rho - 1), "loss_of_mode_aware_ages": 100 * (cost(e[str(r)]["mode_aware"]["ages"]) / rho - 1), "never": 100 * (cost([len(t.n) for t in tools]) / rho - 1)}
    (X.RUN / "results/table_order.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
