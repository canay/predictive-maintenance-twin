"""Loads the program of Koutas and Straub (2026) without changing it. Two of its imports are only needed to store files and to start
several processes; empty modules stand in for them, and any use of them stops the run.

The program is not part of this archive:  git clone https://github.com/Dakout/leaf_it_to_renewal  (commit in COMMIT below).
Set F08_EXTERNAL to its folder; the default is ../external/leaf_it_to_renewal.
"""
import contextlib
import hashlib
import io
import os
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = Path(os.environ.get("F08_EXTERNAL", HERE.parent / "external/leaf_it_to_renewal"))
COMMIT = "6101479d16121a85d23d202881aed8773f63df1e"
STEP, LEAD = 10.0, 11.0
RATIOS = [k / 100 for k in range(1, 10)] + [k / 10 for k in range(1, 10)]


def _stand_in(name, *parts):
    m = types.ModuleType(name)

    def stop(*a, **k):
        raise RuntimeError(f"{name} is only a stand-in and must not be used")

    for p in parts:
        setattr(m, p, stop)
    sys.modules[name] = m
    return m


def load():
    for n in ("h5py",):
        if n not in sys.modules:
            _stand_in(n, "File", "special_dtype")
    if "pathos" not in sys.modules:
        p = _stand_in("pathos")
        p.multiprocessing = _stand_in("pathos.multiprocessing", "ProcessPool", "cpu_count")
    if str(SOURCE) not in sys.path:
        sys.path.insert(0, str(SOURCE))
    work = tempfile.mkdtemp(prefix="external_logs_")            # the program writes log files into the working folder
    os.chdir(work)
    from config import config
    from order_agent import OrderAgent
    from replacement_agent import ReplacementAgent
    from simulator import Simulator

    assert config["Delta_T"] == STEP and config["L"] == LEAD and (config["mu_TF"], config["sigma_TF"]) == (225, 40)
    return config, Simulator, ReplacementAgent, OrderAgent


def hashes():
    return {p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in sorted(SOURCE.glob("*.py"))}


@contextlib.contextmanager
def silent():
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def sample(simulator_class, config, seed, n):
    """Lives and predictions from the simulator of the article. Its noise uses the global generator, so both generators get the seed."""
    s = simulator_class(cf=dict(config))
    s.set_new_seed(seed)
    np.random.seed(seed % 2**32)
    life = s.draw_tf_samples(Ns=n)
    early = life <= STEP
    life = life[~early]
    return life, s.mu_ln_RUL_pred_k_given_tf_vec(tf_vec=life), int(early.sum())


def decisions(rule, mu):
    """Decision of a policy of the program at every decision time at which the component still works."""
    act = np.zeros(mu.shape, bool)
    for k in range(mu.shape[1]):
        works = ~np.isnan(mu[:, k])
        if works.any():
            act[works, k] = rule(mu[works, k]) == 1
    return act
