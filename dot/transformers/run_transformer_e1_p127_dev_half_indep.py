"""Independent half-dose lead-in, with immutable selection evidence."""
import hashlib
import json
from pathlib import Path

from transformer_e1_scale import run

if __name__ == "__main__":
    q=json.loads(Path("transformer_e1_scale_p127_dev_half_indep_lock.json").read_bytes())
    source=Path("transformer_runs/e1_scale_p127_dev_half_dose/dose_audit.json").read_bytes()
    assert hashlib.sha256(source).hexdigest()==q["selection_sha256"]
    a=json.loads(source)
    assert a["gate_pass"] and a["models"]==10 and not a["test_scored"]
    run(q,Path("transformer_runs/e1_scale_p127_dev_half_indep"),False)
