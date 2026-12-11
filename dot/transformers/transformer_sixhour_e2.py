"""Four-block E2 pilot. Original eight-block artifacts are never overwritten."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil

from audit_transformer_e2_provenance import audit as replay
from run_transformer_e2 import train_run, audit as score
from transformer_e2_candidate import digest

D = Path(__file__).resolve().parent


def pilot(source, target, cfg, n):
    if json.loads((source/"manifest.json").read_bytes()) != cfg:
        raise ValueError("source manifest does not match the original lock")
    if not 0 < n <= len(cfg["roots"]) or source.resolve() == target.resolve():
        raise ValueError("bad pilot scope")
    for weight, _ in cfg["roots"][:n]:
        origin, end = source/str(weight), target/str(weight)
        end.mkdir(parents=True, exist_ok=True)
        for p in origin.glob("*.pt"):
            q = end/p.name
            if q.exists():
                if not os.path.samefile(p, q) and digest(p) != digest(q):
                    raise ValueError(f"source artifact differs: {q}")
            else:
                try:
                    os.link(p, q)
                except OSError:
                    tmp = q.with_suffix(".copying")
                    shutil.copyfile(p, tmp)
                    tmp.replace(q)
    return dict(cfg, roots=cfg["roots"][:n])


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("stage", choices=("train", "audit"))
    args = a.parse_args()
    run = D/"transformer_runs"
    target = run/"e2_sixhour_pilot"
    if args.stage == "train":
        cfg = json.loads((D/"transformer_e2_lock.json").read_bytes())
        train_run(target, pilot(run/"e2_search_locked", target, cfg, 4))
    else:
        print(replay(target), flush=True)
        if not (target/"test.json").exists():
            score(target)
