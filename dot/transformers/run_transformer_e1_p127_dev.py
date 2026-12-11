"""Run the sealed mod-127 intervention development trial, without test scores."""
import hashlib
import json
from pathlib import Path

from transformer_e1_scale import run

if __name__ == "__main__":
    q = json.loads(Path("transformer_e1_scale_p127_dev_lock.json").read_bytes())
    evidence = Path("transformer_runs/scaling_p127_dev_6k/summary.json").read_bytes()
    assert hashlib.sha256(evidence).hexdigest() == q["selection_sha256"]
    assert json.loads(evidence)["gate_pass"]
    run(q, Path("transformer_runs/e1_scale_p127_dev"), False)
