"""Frozen mod-127 lead-in with separate founder and child AdamW decay."""
import hashlib
import json
from pathlib import Path

from transformer_e1_scale import run

if __name__ == "__main__":
    q = json.loads(Path("transformer_e1_scale_p127_dev_split_wd_lock.json").read_bytes())
    d = Path("transformer_runs/e1_scale_p127_founder_dev_low_wd")
    raw = (d/"result.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == q["selection_sha256"]
    for item in json.loads(raw)["roots"]:
        assert item["founder_gate"]
        for k, z in item["founders"].items():
            assert hashlib.sha256((d/str(item["root"])/f"founder_{k}.pt").read_bytes()).hexdigest() == z["sha256"]
    run(q, Path("transformer_runs/e1_scale_p127_dev_split_wd"), False)
