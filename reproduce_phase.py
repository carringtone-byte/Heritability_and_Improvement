"""Repeat the validation-only G10-G12 decoder phase intervention."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import runpy
import shutil
import sys

from reproduce_experiment import CODE, load
from repro_evidence import EVIDENCE, ROOT, digest

REF = EVIDENCE / "transformer_full_interp" / "decoder"


def equal_scores(path: Path):
    def rows(p):
        with p.open(encoding="utf-8", newline="") as f:
            rows = {}
            for row in csv.DictReader(f):
                key = tuple(row[k] for k in ("root", "k", "g", "arm", "template"))
                if key in rows:
                    raise ValueError(f"Duplicate row: {key}")
                rows[key] = row
        return rows
    a, b = rows(path), rows(REF / path.name)
    if len(a) != 120 or a.keys() != b.keys():
        raise ValueError("Unexpected phase intervention roster")
    fields = ("n", "est", "tgt", "native", "estimated_output", "estimated_input_A", "known_output",
              "known_input_A", "reverse_control_output")
    mismatch = [(key, f) for key in a for f in fields if abs(float(a[key][f]) - float(b[key][f])) > 1e-7]
    print(f"Compared {len(a)} validation rows across {len(fields)} fields; differences: {len(mismatch)}")
    if mismatch:
        raise SystemExit(f"First mismatches: {mismatch[:10]}")


def main():
    if not __debug__:
        raise SystemExit("Do not use python -O.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("replay", "train"))
    p.add_argument("--source", type=Path, required=True,
                   help="Existing decoder mechanism archive for replay; audited sentence run for train")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    src, out = a.source.resolve(strict=True), a.out.resolve()
    if src.is_relative_to(out) or out.is_relative_to(src) or out == ROOT or any(
            out.is_relative_to(ROOT / n) for n in ("evidence", "dot", "codex", ".git")):
        p.error("Use a new, separate output directory outside source and evidence.")
    if out.exists() and any(out.iterdir()):
        p.error("Use a new output directory.")
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(CODE))
    import torch
    import transformer_p31_sentence_decoder as model
    import transformer_full_interp_decoder as interp
    interp.OUT = out
    if a.mode == "train":
        if not torch.cuda.is_available():
            p.error("Full-budget phase-lineage training requires CUDA.")
        if len(load(src / "audit.json")["hashes"]) != 410:
            p.error("A fully audited 410-checkpoint sentence run is required.")
        model.BASE = src
        for script in ("transformer_full_interp_decoder_channel", "transformer_full_interp_decoder_phase_lineage"):
            sys.argv[:] = [script]
            runpy.run_module(script, run_name="__main__")
    else:
        # Pin the phase chain to the bundled results and weight hashes, not archive-supplied metadata.
        for folder, key in (("channel_forks", "variant"), ("phase_lineage", "arm")):
            reference = REF / folder / "results.json"
            target = out / folder
            target.mkdir()
            shutil.copyfile(reference, target / "results.json")
            for row in load(reference):
                if row[key] not in ("analytic_matched", "counterfactual_phase"):
                    continue
                name = row["ck"]
                if Path(name).name != name:
                    raise ValueError(f"Invalid checkpoint pathname: {name}")
                shutil.copyfile(src / folder / name, target / name)
                if digest(target / name) != row["sha"]:
                    raise ValueError(f"Checkpoint differs from archived hash: {folder}/{name}")
    runpy.run_module("transformer_full_interp_decoder_phase_repair", run_name="__main__")
    if a.mode == "replay":
        equal_scores(out / "decoder_phase_repair.csv")


if __name__ == "__main__":
    main()
