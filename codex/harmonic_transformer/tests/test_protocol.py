"""Smoke the normal DAG, closure, and evaluator on isolated temporary data."""
from pathlib import Path
import subprocess

import pytest

from evaluation.run import evaluate
from src.data import load
from src.protocol import make_manifest
from src.run import execute
from src.train import setup


@pytest.mark.parametrize("study", ["E2", "E3", "E4", "E5", "E6"])
def test_study_graph(tmp_path, monkeypatch, study):
    root = Path.cwd()
    config_root = tmp_path / "configs"
    config_root.mkdir()
    (config_root / "design.json").write_bytes((root / "configs/design.json").read_bytes())
    monkeypatch.chdir(tmp_path)
    subprocess.run(["git", "init", "-q"], check=True)
    subprocess.run(["git", "-c", "user.name=Smoke", "-c", "user.email=smoke@example.invalid",
                    "commit", "--allow-empty", "-qm", "Test-only revision"], check=True)
    config = {"architecture": {"width": 8, "hidden": 12, "heads": 2},
              "steps": 1, "log_every": 1, "lr": .002, "weight_decay": 1.,
              "temperature": 2., "beta": .5, "founder_penalty": 1.}
    plan = make_manifest(study, "confirmation", 1, 5, config, .01)
    device = setup("cpu")
    if study == "E4":
        with pytest.raises(FileNotFoundError):
            evaluate(study, "confirmation", device)
    execute(study, "confirmation", device)
    root = Path("runs") / study / "confirmation"
    closed = load(root / "closed.json")
    assert len(closed["fits"]) == plan["max_fits"]
    records = [load(root / "fits" / run / "complete.json") for run, _, _ in closed["fits"]]
    assert all(r["empty_optimizer_on_entry"] for r in records)
    if study == "E4":
        swaps = [r for r in records if r["arm"] == "SWAP"]
        assert len(swaps) == 2
        assert swaps[0]["packet_metadata"]["parent"] == swaps[1]["lineage_parent"]
        assert swaps[1]["packet_metadata"]["parent"] == swaps[0]["lineage_parent"]
        evaluate(study, "confirmation", device)
        assert (Path("outputs/E4/confirmation") / "evaluated.json").exists()
    if study == "E6":
        assert all(r["task"] == "sub" for r in records if r["arm"].startswith("BRIDGE"))

