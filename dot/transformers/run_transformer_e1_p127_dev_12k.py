"""Evaluate the longer dev-only horizon; never reload or modify the 6k trial."""
import hashlib
import json
from pathlib import Path

from transformer_e1_scale import run

if __name__ == "__main__":
    q = json.loads(Path("transformer_e1_scale_p127_dev_12k_lock.json").read_bytes())
    old = Path("transformer_runs/e1_scale_p127_dev")
    assert hashlib.sha256((old/"result.json").read_bytes()).hexdigest() == q["selection_sha256"]
    assert json.loads((old/"provenance_audit.json").read_bytes())["models"] == 18
    run(q, Path("transformer_runs/e1_scale_p127_dev_12k"), False)
