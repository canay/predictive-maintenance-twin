"""Share of rejected null samples for the inference procedures that were exchanged before the first fault suite was frozen.

    python inference_size.py        results/inference_size.json

Null samples are drawn as in the resolution check: rows of the centred contrasts of one reference study, with replacement.
"""
import json
import sys
from pathlib import Path

import numpy as np

RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUN.parents[1] / "experiments/seeded_faults_1/src"))
import checks as C  # noqa: E402
import systems as S  # noqa: E402

N, B = 4000, 599


def fixed_scale(D, rng):
    """First choice for the k-out-of-n system: bootstrap maximum with the standard error of the sample as a fixed scale."""
    n = len(D)
    m, se = D.mean(axis=0), D.std(axis=0, ddof=1) / np.sqrt(n)
    x = np.abs((D - m)[rng.integers(0, n, (B, n))].mean(axis=1)) / se
    crit = np.sort(x.max(axis=1))[int(np.ceil(0.95 * (B + 1))) - 1]
    return bool((np.abs(m) / se > crit).any())


def percentile(D, rng):
    """First choice for age replacement: percentile bootstrap interval of the mean."""
    x = D[:, 0]
    m = np.sort(x[rng.integers(0, len(x), (B, len(x)))].mean(axis=1))
    return bool(m[int(0.025 * (B + 1)) - 1] > 0 or m[int(0.975 * (B + 1)) - 1] < 0)


out = {}
for s, first, name in (("S2", fixed_scale, "bootstrap maximum with a fixed scale"), ("S3", percentile, "percentile bootstrap interval")):
    base, rng, par = C.study_geometry(s), np.random.default_rng([2711600000, int(s[1])]), {**S.setting(s, 10), "B": B}
    a = b = 0
    for _ in range(N):
        D = base[rng.integers(0, len(base), len(base))]
        a += first(D, rng)
        b += any(S.REFERENCE[f"{s}_infer"](D, int(rng.integers(2 ** 31)), par))
    out[s] = {"first_choice": name, "pools": len(base), "rejected_first": a / N, "rejected_used": b / N, "null_samples": N}
    print(s, out[s])
(RUN / "results/inference_size.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
