"""Run or replay the frozen mod-31 experiments with explicit, separate output folders."""
from __future__ import annotations

import argparse
import csv
import importlib
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

from repro_evidence import EVIDENCE, ROOT, checkpoints, digest

RUNS = {
    "sentence": ("p31_sentence_decoder_v4", "transformer_p31_sentence_decoder"),
    "numeric": ("p31_packet_g10", "transformer_p31_packet_g10"),
}
CODE = ROOT / "dot" / "transformers"


def load(path):
    return json.loads(path.read_bytes())


def frozen(folder, mod):
    ref = load(EVIDENCE / folder / "manifest.json")
    config = ref["cfg"] if "cfg" in ref else ref
    expected = {**mod.CFG, "device": config["device"]}
    if json.loads(json.dumps(expected)) != config:
        raise RuntimeError("Archived protocol does not match the imported code.")
    return ref, config


def runtime(mod, track, config, out, stage):
    if stage in ("audit", "score") and (out / "heldout.json").exists():
        raise RuntimeError("Held-out output already exists. Use a separate, new directory.")
    if stage == "train" and any((out / name).exists() for name in ("audit.json", "heldout.json")):
        raise RuntimeError("This run has already been audited or scored.")
    if stage == "score" and not (out / "audit.json").is_file():
        raise RuntimeError("Score requires a completed audit in this directory.")
    if track == "sentence":
        mod.run(config, out, stage)
    elif stage == "train":
        mod.scan(out, config, stage)
    elif stage == "audit":
        audit, _ = mod.scan(out, config, stage)
        mod.savejson(out / "audit.json", audit)
    else:
        _, rows = mod.scan(out, config, stage, load(out / "audit.json"))
        if len(rows) != len(config["roots"]) * len(mod.MODES) * (1 + config["generations"] * len(mod.ARMS)):
            raise RuntimeError("Unexpected number of scored endpoints.")
        mod.savejson(out / "heldout.json", dict(audit_sha=digest(out / "audit.json"), rows=rows))
        mod.summary(out, rows)
    if stage == "audit":
        print(f"Audited {len(load(out / 'audit.json')['hashes'])} checkpoint paths.")


def flatten(track, rows):
    for r in rows:
        if track == "sentence":
            for wording in ("seen", "new"):
                yield (r["root"], r["k"], r["g"], r["arm"], wording), r[wording]
        else:
            yield (r["root"], r["mode"], r["generation"], r["arm"], ""), r["test"]


def compare(track, folder, out):
    """Compare outcomes, not serialization; count arm/root/mode/wording mismatches."""
    fields = (("acc", "share", "only", "delete", "shift", "alt_stable", "lex_delete", "lex_shift",
               "lex_alt_stable", "lex_oracle", "pass", "strong") if track == "sentence" else
              ("acc", "spectral", "causal", "phase_mae", "phase_exact", "margin", "harmonic_margin",
               "residual_margin", "overturn", "rescue", "markers", "joint"))
    actual = {tuple(map(str, k)): r for k, r in flatten(track, load(out / "heldout.json")["rows"])}
    ref = {}
    with (EVIDENCE / folder / "per_lineage.csv").open(encoding="utf-8", newline="") as handle:
        for r in csv.DictReader(handle):
            k = (r["root"], r["mode"], r.get("g", r.get("generation")), r["arm"], r.get("wording", ""))
            if k in ref:
                raise RuntimeError(f"Duplicate reference row {k}")
            ref[k] = r
    if ref.keys() != actual.keys():
        raise RuntimeError(f"Scored roster differs: {len(ref)} archived vs {len(actual)} generated.")
    largest = {f: 0.0 for f in fields}
    mismatch = []
    for k, r in ref.items():
        for name in fields:
            val = actual[k][name]
            if r[name] in {"True", "False"}:
                if str(val) != r[name]:
                    mismatch.append([k, name, r[name], val])
            else:
                delta = abs(float(r[name]) - float(val))
                largest[name] = max(largest[name], delta)
                # Fraction metrics are empirical proportions; a single different item is a mismatch.
                tol = 3e-4 if name in ("spectral", "causal", "phase_mae", "margin",
                                       "harmonic_margin", "residual_margin", "share") else 1e-7
                if not math.isfinite(delta) or delta > tol:
                    mismatch.append([k, name, r[name], val])
    (out / "comparison.json").write_text(json.dumps(dict(rows=len(ref), fields=fields, max_abs=largest,
            outside_tolerance=mismatch), indent=2) + "\n", encoding="utf-8")
    print(f"Compared {len(ref)} independently scored rows across {len(fields)} metrics; "
          f"{len(mismatch)} values outside tolerance. See comparison.json.")
    return not mismatch


def code_digest():
    paths = sorted(CODE.glob("*.py")) + [Path(__file__), ROOT / "repro_evidence.py"]
    parts = [f"{p.relative_to(ROOT).as_posix()}:{digest(p)}" for p in paths]
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def git_revision():
    return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()


def main():
    if not __debug__:
        raise SystemExit("Do not use python -O. Scientific audit assertions must remain enabled.")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("track", choices=RUNS)
    ap.add_argument("stage", choices=("train", "audit", "score", "replay", "pilot", "smoke"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--archive", type=Path, help="Original checkpoint directory, required only for replay")
    ap.add_argument("--device", choices=("cpu", "cuda"))
    args = ap.parse_args()
    if (args.stage == "replay") != (args.archive is not None):
        ap.error("Supply --archive only for replay, using the original run folder.")
    if args.stage != "train" and args.stage != "pilot" and args.device is not None:
        ap.error("--device applies only to training (audit/score inherit the manifest).")
    if args.stage == "pilot" and args.track != "sentence":
        ap.error("The full-budget development pilot is implemented only for sentence.")
    out = args.out.resolve()
    forbidden = (ROOT / "evidence", ROOT / "dot", ROOT / "codex", ROOT / ".git")
    if out == ROOT or any(out.is_relative_to(p) for p in forbidden):
        ap.error("Use an output outside the source and evidence trees (such as .local/runs).")
    if args.archive is not None:
        archive = args.archive.resolve(strict=True)
        if out.is_relative_to(archive) or archive.is_relative_to(out):
            ap.error("The archive and output must be separate, non-nested directories.")
    sys.path.insert(0, str(CODE))
    import torch
    torch.set_num_threads(2)
    folder, module = RUNS[args.track]
    mod = importlib.import_module(module)
    ref, config = frozen(folder, mod)
    manifest = out / "manifest.json"
    receipt = out / "reproduction.json"

    if args.stage in ("replay", "pilot", "train", "smoke"):
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        if args.stage == "smoke":
            device = "cpu"
        if args.stage == "replay":
            # Numeric evaluator operates on CPU without consulting the training device.
            device = "cpu" if args.track == "sentence" else config["device"]
        elif device == "cuda" and not torch.cuda.is_available():
            ap.error("CUDA requested but unavailable.")
        config["device"] = device
        mode = "historical-replay" if args.stage == "replay" else (
            "development-pilot" if args.stage == "pilot" else args.stage if args.stage == "smoke" else "full-retrain")
        identity = dict(track=args.track, protocol=folder, source=git_revision(), mode=mode,
                        code_sha256=code_digest(), python=sys.version.split()[0], torch=torch.__version__,
                        cuda_build=torch.version.cuda,
                        device=("cpu" if args.stage == "replay" else device),
                        gpu=(torch.cuda.get_device_name(0) if device == "cuda" and args.stage != "replay" else None))
        out.mkdir(parents=True, exist_ok=True)
        if receipt.exists():
            if args.stage != "train" or load(receipt) != identity:
                ap.error("Choose a new output. Only a matching, unaudited training run can resume.")
        else:
            if any(out.iterdir()):
                ap.error("Choose an empty output directory.")
            receipt.write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")
    else:
        identity = load(receipt)
        if identity["track"] != args.track or identity["mode"] != "full-retrain":
            ap.error("Separate audit and score are only for a full retrain.")
        if identity["source"] != git_revision() or identity["code_sha256"] != code_digest():
            ap.error("Checkout revision changed since training.")
        config["device"] = identity["device"]
        if args.track == "sentence" and config["device"] == "cuda" and not torch.cuda.is_available():
            ap.error("Use the training device for scoring this run.")
    if args.stage == "replay":
        checkpoints(folder, archive)
        audit = load(EVIDENCE / folder / "audit.json")
        for rel, sha in audit["hashes"].items():
            target = out / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(archive / rel, target)
            if digest(target) != sha:
                raise RuntimeError(f"Archive changed during copy: {rel}")
        if args.track == "sentence":
            mod.savejson(manifest, ref)
        else:
            shutil.copyfile(archive / "manifest.json", manifest)
        runtime(mod, args.track, config, out, "audit")
        runtime(mod, args.track, config, out, "score")
        if not compare(args.track, folder, out):
            raise SystemExit(2)
    elif args.stage == "smoke":
        if args.track == "sentence":
            config.update(seeds=mod.DEV[:1], gens=2, steps=4, device="cpu")
        else:
            config.update(roots=((1991021, 1992021),), width=16, founder_steps=3,
                          early_end=2, endpoints=[2, 5], generations=3, device="cpu")
        runtime(mod, args.track, config, out, "train")
        for step in ("score", "audit", "score", "score"):
            blocked = ((step == "score" and not (out / "audit.json").exists())
                       or (out / "heldout.json").exists())
            try:
                runtime(mod, args.track, config, out, step)
            except RuntimeError as exc:
                if not blocked or not ("completed audit" in str(exc) or "already exists" in str(exc)):
                    raise
                print(f"Expected guard: {exc}")
            else:
                if blocked:
                    raise RuntimeError("Held-out guard failed")
        print("Smoke only: deliberately tiny budgets and development or fixture roots.")
    elif args.stage == "pilot":
        config.update(seeds=mod.DEV[:1], gens=2, arms=("transport",))
        runtime(mod, args.track, config, out, "train")
        runtime(mod, args.track, config, out, "audit")
        print("Development roots only. Validation metrics are in each checkpoint history; no held-out score opened.")
    else:
        runtime(mod, args.track, config, out, args.stage)
        if args.stage == "score":
            compare(args.track, folder, out)
            print("Full retrain: archived differences are diagnostic, not a bitwise reproduction requirement.")


if __name__ == "__main__":
    main()
