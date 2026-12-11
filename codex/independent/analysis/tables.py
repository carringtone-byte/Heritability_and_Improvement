"""Flatten immutable evaluator output for analysis and downstream plotting."""
import csv
from pathlib import Path

from src.data import digest, load


def mode_scores(metrics, mode):
    contrast = metrics["output"]["contrast"]
    signed = None if contrast is None else contrast * (1 if mode == 1 else -1)
    site = metrics["sites"]["final"]["modes"]
    target, alternative = site[str(mode)], site[str(8 - mode)]
    loss = target["remove"]["damage"]["loss"]
    return {"spectral": signed, "causal": loss - alternative["remove"]["damage"]["loss"],
            "causal_random": loss - target["matched"]["damage"]["loss"]}


def flatten(row):
    run, metrics, mode = row["run"], row["metrics"], row["mode"]
    out = {k: run[k] for k in ("arm", "generation", "block", "id", "task", "seconds", "updates",
                                "train_examples", "train_tokens", "packet_bytes", "grokking_rule_passed")}
    out.update(mode=mode, val_auc=run["val_accuracy_auc"], **metrics["base"],
               interaction=metrics["sites"]["final"]["interaction"],
               packet_contrast=None if row["packet"] is None else row["packet"]["contrast"])
    for m in (1, 7):
        out.update({f"{key}_mode{m}": value for key, value in mode_scores(metrics, m).items()})
    out.update({key: out.get(f"{key}_mode{mode}") for key in ("spectral", "causal", "causal_random")})
    return out


def read(study, cohort):
    root = Path("outputs") / study / cohort
    path = root / "results.json"
    if digest(path) != load(root / "evaluated.json")["results_sha256"]:
        raise RuntimeError(f"Changed result table {path}")
    raw = load(path)
    rows = [flatten(row) for row in raw]
    with (root / "summary.csv").open("w", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(handle, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return raw, rows

