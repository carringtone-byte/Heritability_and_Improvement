"""Read-only progress audit for locked E1; never reads partial model scores."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
BRANCHES = ("soft1", "soft7", "shuffle1", "shuffle7", "hard", "replay1", "replay7")
FOUNDERS = ("founder_1.pt", "founder_7.pt")


def audit(dst, locked_cfg, verify=False):
    cfg_bytes = locked_cfg.read_bytes()
    cfg = json.loads(cfg_bytes)
    manifest = dst / "manifest.json"
    if manifest.is_file() and cfg != json.loads(manifest.read_bytes()):
        raise ValueError("run manifest differs from locked config")
    if verify and not (dst / "result.json").is_file():
        raise ValueError("hash verification requires a completed result manifest")
    expected = set()
    completed = set()
    roots = {}
    for seed, _ in cfg["roots"]:
        root = dst / str(seed)
        gens = [
            [root / f"g{g:02d}_{arm}.pt" for arm in BRANCHES]
            for g in range(1, cfg["generations"] + 1)
        ]
        files = [root / f for f in FOUNDERS] + [f for gen in gens for f in gen]
        present = {f for f in files if f.is_file() and f.stat().st_size > 0}
        contiguous_g = 0
        if all(root / f in present for f in FOUNDERS):
            for gen, fs in enumerate(gens, 1):
                if not all(f in present for f in fs):
                    break
                contiguous_g = gen
        roots[str(seed)] = dict(completed=len(present), expected=len(files),
                                generations_complete=contiguous_g)
        expected.update(files)
        completed.update(present)
    extras = sorted(str(p.relative_to(dst)) for p in set(dst.glob("*/*.pt")) - expected)
    last = max((f.stat().st_mtime for f in completed), default=None)
    verified = 0
    if verify:
        report = json.loads((dst / "result.json").read_bytes())
        if report.get("locked_test") is not True:
            raise ValueError("not a locked test report")
        checks = {}
        for r in report["roots"]:
            root = dst / str(r["root"])
            entries = [(root / f"founder_{k}.pt", v["sha256"]) for k,v in r["founders"].items()]
            for g, arms in enumerate(r["generations"], 1):
                entries.extend((root / f"g{g:02d}_{a}.pt", v["sha256"]) for a,v in arms.items())
            for f, digest in entries:
                if f in checks:
                    raise ValueError(f"duplicate result entry: {f}")
                checks[f] = digest
        if set(checks) != expected or completed != expected or extras:
            raise ValueError("incomplete or unexpected checkpoint roster")
        for f, digest in checks.items():
            if hashlib.sha256(f.read_bytes()).hexdigest() != digest:
                raise ValueError(f"checkpoint digest mismatch: {f}")
            verified += 1
    return dict(checked_utc=datetime.now(timezone.utc).isoformat(),
                lock_sha256=hashlib.sha256(cfg_bytes).hexdigest(),
                checkpoint_count=len(completed), expected_count=len(expected),
                last_checkpoint_utc=datetime.fromtimestamp(last, timezone.utc).isoformat() if last else None,
                unexpected_checkpoints=extras, roots=roots, hashes_verified=verified,
                result_ready=(dst / "result.json").is_file(),
                analysis_ready=(dst / "analysis.json").is_file())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    print(json.dumps(audit(HERE / "transformer_runs" / "e1_locked",
                           HERE / "transformer_e1_lock.json", args.verify), indent=2))
