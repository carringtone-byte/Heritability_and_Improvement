"""Portable, read-only evidence workflows for RSI Combined."""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path, PurePosixPath
from statistics import mean

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evidence" / "dot" / "transformers"
ARCHIVES = {
    "p31_sentence_decoder_v4": (410, "manifest_sha"),
    "p31_packet_g10": (790, "manifest_sha"),
    "p31_dose_duration": (85, "manifest_hash"),
    "p31_packet_timing": (70, "manifest_sha"),
}
PLOT_GROUPS = (
    ("Sentence decoder", "p31_sentence_decoder_v4", "g", "strong",
     ("transport", "guided", "codec", "shuffled")),
    ("Numeric Transformer", "p31_packet_g10", "generation", "joint",
     ("early_live", "continuous_live", "early_replay", "early_shuffle")),
)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def checkpoints(run: str, directory: Path) -> None:
    """Verify original checkpoint bytes without loading PyTorch or writing files."""
    reference = EVIDENCE / run
    audit = json.loads((reference / "audit.json").read_bytes())
    count, manifest_key = ARCHIVES[run]
    hashes = audit["hashes"]
    if len(hashes) != count or audit[manifest_key] != digest(reference / "manifest.json"):
        raise SystemExit(f"Invalid archived manifest or checkpoint count: {run}")
    directory = directory.resolve(strict=True)
    if not directory.is_dir():
        raise SystemExit(f"Expected a run directory: {directory}")
    if digest(directory / "manifest.json") != audit[manifest_key]:
        raise SystemExit("Local run manifest differs from the archived manifest.")
    failures = []
    for rel, expected in hashes.items():
        path = PurePosixPath(rel)
        if path.is_absolute() or ".." in path.parts:
            raise SystemExit(f"Unsafe path in archive: {rel}")
        full = (directory / path).resolve()
        if not full.is_relative_to(directory):
            raise SystemExit(f"Checkpoint leaves selected directory: {rel}")
        if not full.is_file():
            failures.append(f"missing: {rel}")
        elif digest(full) != expected:
            failures.append(f"SHA-256 mismatch: {rel}")
    if failures:
        raise SystemExit(f"{len(failures)}/{count} failed checks:\n" + "\n".join(failures[:20]))
    print(f"{run}: verified original manifest and {count} checkpoint SHA-256 hashes.")


def rates(rows: list[dict], key: str) -> tuple[float, float, float]:
    """Exact finite enumeration of the five-root bootstrap, two modes per root."""
    blocks = defaultdict(list)
    for r in rows:
        value = r[key].lower()
        blocks[r["root"]].append((r["mode"], {"true": 1.0, "false": 0.0}[value]
                                  if key in ("strong", "joint") else float(value)))
    if len(blocks) != 5 or any(sorted(k for k, _ in b) != ["1", "7"] for b in blocks.values()):
        raise ValueError("Expected five independent roots, each with modes 1 and 7.")
    values = [mean(v for _, v in blocks[k]) for k in sorted(blocks)]
    boot = sorted(mean(sample) for sample in itertools.product(values, repeat=len(values)))
    def percentile(q: float) -> float:
        idx = q * (len(boot) - 1)
        low = int(idx)
        return boot[low] + (idx - low) * (boot[low + 1] - boot[low])
    return (100 * mean(values), 100 * percentile(.025), 100 * percentile(.975))


def build_table() -> list[dict]:
    out = []
    for model, folder, gen, certificate, arms in PLOT_GROUPS:
        with (EVIDENCE / folder / "per_lineage.csv").open(encoding="utf-8-sig", newline="") as f:
            data = list(csv.DictReader(f))
        for arm in arms:
            rows = [r for r in data if r[gen] == "10" and r["arm"] == arm
                    and (gen != "g" or r["wording"] == "new")]
            a, lo, hi = rates(rows, "acc")
            b, blo, bhi = rates(rows, certificate)
            out.append(dict(model=model, source=folder, arm=arm, generation=10,
                            split="held-out; unseen wording" if gen == "g" else "held-out",
                            certificate=certificate, independent_roots=5,
                            lineages=len(rows), passes=sum(r[certificate] == "True" for r in rows),
                            accuracy_pct=a, acc_lo=lo, acc_hi=hi,
                            certified_pct=b, cert_lo=blo, cert_hi=bhi))
    return out


def figures(output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = build_table()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "g10_endpoints.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    fig, axes = plt.subplots(2, 2, figsize=(11, 6), layout="constrained")
    specs = (("Held-out accuracy", "accuracy_pct", "acc", "#243a69"),
             ("Classified as passing", "certified_pct", "cert", "#087f74"))
    for i, (model, *_rest) in enumerate(PLOT_GROUPS):
        sel = [r for r in rows if r["model"] == model]
        for j, (title, key, interval, color) in enumerate(specs):
            ax = axes[i, j]
            y = range(len(sel))
            values = [r[key] for r in sel]
            limits = [[max(0, r[key]-r[interval+"_lo"]) for r in sel],
                      [max(0, r[interval+"_hi"]-r[key]) for r in sel]]
            ax.errorbar(values, y, xerr=limits, fmt="o", color=color, capsize=3)
            ax.set_yticks(y, [r["arm"].replace("_", " ") for r in sel])
            ax.invert_yaxis()
            ax.set_title(model + ": " + title, loc="left", fontsize=11)
            ax.set(xlim=(-4, 104), xlabel="Percent")
            ax.set_xticks(range(0, 101, 20))
            ax.grid(axis="x", alpha=0.22)
            if j == 1:
                for yv, row in enumerate(sel):
                    ax.annotate(f'{row["passes"]}/{row["lineages"]}', (row[key], yv),
                                xytext=(6, 6), textcoords="offset points", fontsize=8)
    fig.suptitle("Generation 10: arithmetic competence and Fourier preservation", fontsize=15)
    fig.supxlabel("Five paired root blocks per arm. Sentence: strong certificate, unseen wording. "
                  "Numeric: joint certificate. Intervals are root-block bootstrap percentiles.",
                  fontsize=8)
    fig.savefig(output / "g10_endpoints.png", dpi=180)
    plt.close(fig)
    print(f"Wrote G10 comparison and source table to {output}")
