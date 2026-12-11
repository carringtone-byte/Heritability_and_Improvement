"""Non-destructive entry points for the four provenance-preserving research tracks."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

if not __debug__:
    raise SystemExit("Do not use python -O: validation and experiment assertions must remain enabled.")

ROOT = Path(__file__).resolve().parent
PY = sys.executable
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONHASHSEED="0", PYTHONUTF8="1")
ENV.pop("PYTHONPATH", None)
ENV.pop("PYTHONHOME", None)


def run(track: Path, *args: str) -> None:
    print(f"[{track.name}] {' '.join(args)}", flush=True)
    subprocess.run([PY, "-B", *args], cwd=track, env=ENV, check=True)


def verify() -> None:
    import re
    token_pattern = re.compile(rb"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----|gh[pousr]_[A-Za-z0-9]{30,}|AIza[0-9A-Za-z_-]{35}|AKIA[0-9A-Z]{16}|sk-(?:proj-)?[A-Za-z0-9_-]{30,}")
    with (ROOT / "SOURCE_MANIFEST.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    tracked = subprocess.check_output(["git", "-C", str(ROOT), "ls-files", "-z"]).decode().split("\0")
    paths = [x for x in tracked if x]
    assert len({r["path"] for r in rows}) == len(rows)
    for row in rows:
        full = (ROOT / row["path"]).resolve()
        assert full.is_relative_to(ROOT), row["path"]
        b = full.read_bytes()
        assert len(b) == int(row["bytes"]), row["path"]
        assert hashlib.sha256(b).hexdigest() == row["sha256"], row["path"]
        if full.suffix.lower() not in (".png",):
            assert not token_pattern.search(b), f"Review possible credential in {row['path']}"
    for path in paths:
        q = Path(path)
        assert q.suffix.lower() not in {".pt", ".pth", ".ckpt", ".safetensors", ".zip", ".pkl", ".pdf"}
        assert not set(q.parts).intersection({"sealed", "__pycache__", ".venv", ".git"})
    print(f"Verified {len(rows):,} imported files against original SHA-256; no tracked weights or sealed directories.")


def smoke() -> None:
    # Use a short base so deeply nested Codex run paths also fit on Windows.
    shorter = ROOT.parent if os.name == "nt" else None
    with tempfile.TemporaryDirectory(prefix="rsi-", dir=shorter) as p:
        for track in ("independent", "harmonic_transformer"):
            run(ROOT / "codex" / track, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                "--basetemp", str(Path(p) / track[0]),
                "-k", "not test_cuda_graph_matches_eager_updates")
        run(ROOT / "dot", "-m", "unittest", "test_rsi", "test_recipe_rsi")
        tr = ROOT / "dot" / "transformers"
        run(tr, "-m", "unittest", "test_transformer_replication", "test_transformer_e1_scale",
            "test_transformer_e2_candidate", "test_transformer_e2_recipes")
        t = Path(p) / "decoder"
        t.mkdir()
        for file in tr.glob("*.py"):
            shutil.copyfile(file, t / file.name)
        for stage in ("train", "audit", "score"):
            run(t, "transformer_p31_sentence_decoder.py", stage, "--smoke")
        out = t / "transformer_runs" / "p31_sentence_decoder_v4_smoke"
        assert len(list(out.rglob("*.pt"))) == 18
        assert len(json.loads((out / "heldout.json").read_text())["rows"]) == 18
        print("Decoder smoke: 18 generated, audited and scored endpoints. No research-test data was opened.")



def results() -> None:
    """Recompute key tables without training, model weights, or sealed split files."""
    import statistics
    e = ROOT / "evidence" / "dot" / "transformers"
    def rows(rel):
        with (e / rel).open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    def mean(rs, k):
        return 100 * statistics.mean(float(r[k]) for r in rs)
    d = [r for r in rows("p31_sentence_decoder_v4/per_lineage.csv")
         if r["arm"] == "transport" and r["g"] == "10" and r["wording"] == "new"]
    assert len(d) == 10 and len({r["root"] for r in d}) == 5
    strong = sum(r["strong"].lower() == "true" for r in d)
    print(f"Sentence G10, untrained wording (held-out archived): {mean(d, 'acc'):.2f}%, {strong}/{len(d)} strong.")
    assert round(mean(d, "acc"), 1) == 95.3 and strong == 8
    n = [r for r in rows("p31_packet_g10/per_lineage.csv")
         if r["arm"] == "early_live" and r["generation"] == "10"]
    assert len(n) == 10 and len({r["root"] for r in n}) == 5
    joint = sum(r["joint"].lower() == "true" for r in n)
    print(f"Numeric early-live G10 (held-out archived): {mean(n, 'acc'):.2f}%, {joint}/{len(n)} joint.")
    assert round(mean(n, "acc"), 2) == 98.71 and joint == 0
    l = json.loads((e / "transformer_full_interp/decoder/phase_lineage/results.json").read_text())
    shift = [r for r in l if r["arm"] == "counterfactual_phase" and r["g"] == 12]
    a = [r for r in rows("transformer_full_interp/decoder/decoder_phase_repair.csv")
         if r["arm"] == "counterfactual_phase" and r["g"] == "12"]
    assert len(shift) == 10 and len(a) == 20 and len({r["root"] for r in a}) == 5
    print(f"Shifted G12 (validation archived): wrong rule {mean(shift, 'foil_accuracy'):.1f}%, "
          f"true native {mean(a, 'native'):.1f}%, inverse {mean(a, 'estimated_output'):.1f}%, "
          f"reverse control {mean(a, 'reverse_control_output'):.1f}%.")
    assert [round(mean(shift, "foil_accuracy"), 1), *[round(mean(a, k), 1) for k in
            ("native", "estimated_output", "reverse_control_output")]] == [97.5, 2.3, 95.7, 0.0]



def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("verify", "results", "smoke", "all", "figures", "checkpoints"),
                        default="all", nargs="?")
    parser.add_argument("--output", type=Path, default=ROOT / ".local" / "reproduced",
                        help="Destination for figures and their companion CSV")
    parser.add_argument("--archive", type=Path, help="External directory holding original weights and manifest")
    parser.add_argument("--run", default="p31_sentence_decoder_v4",
                        help="Archive ID; see REPRODUCE.md for supported runs")
    args = parser.parse_args()
    if args.task in {"verify", "all"}:
        verify()
    if args.task in {"results", "all"}:
        results()
    if args.task in {"smoke", "all"}:
        smoke()
    if args.task == "figures":
        from repro_evidence import figures
        figures(args.output)
    if args.task == "checkpoints":
        from repro_evidence import ARCHIVES, checkpoints
        if args.archive is None or args.run not in ARCHIVES:
            parser.error("checkpoints needs --archive and a known --run: " + ", ".join(ARCHIVES))
        try:
            checkpoints(args.run, args.archive)
        except OSError as e:
            parser.exit(1, f"{e}\n")


if __name__ == "__main__":
    main()
