"""Digests of the plan, the programs, and the external program before the first run. python freeze.py PLAN_FILE"""
import json
import sys
from datetime import datetime
from hashlib import sha256
from pathlib import Path

import external as ex

HERE = Path(__file__).resolve().parent
out = HERE.parent / "freeze.json"
assert not out.exists() and not (HERE.parent / "raw").exists(), "already frozen or already run"
plan = Path(sys.argv[1])
d = {"frozen_at": datetime.now().astimezone().isoformat(timespec="seconds"), "plan": {plan.name: sha256(plan.read_bytes()).hexdigest()}, "files": {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(HERE.glob("*.py"))}, "external_commit": ex.COMMIT, "external": ex.hashes()}
out.write_text(json.dumps(d, indent=1), encoding="utf-8", newline="\n")
print(d["frozen_at"], len(d["files"]), "programs")
