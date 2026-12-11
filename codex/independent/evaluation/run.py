"""Read closed checkpoints, independently evaluate, and lock raw result tables."""
import argparse
from pathlib import Path
import platform

import numpy as np
import torch

from evaluation.metrics import geometry, measure
from src.data import answers, digest, dump, load, seed, training_view
from src.packet import decode
from src.protocol import check_sources, path_for, pilot_cohorts
from src.train import model_at, setup, tensors


def evaluate(study, cohort, device):
    root = path_for(study, cohort)
    plan = load(root / "plan.json")
    closed = load(root / "closed.json")
    if digest(root / "plan.json") != closed["plan_sha256"]:
        raise RuntimeError("Run plan and closure disagree")
    if not cohort.startswith("pilot"):
        check_sources(plan)
    out = Path("outputs") / study / cohort
    if (out / "evaluated.json").exists():
        raise FileExistsError(out / "evaluated.json")
    rows = []
    for key, mode, checksum in closed["fits"]:
        directory = root / "fits" / key
        if digest(directory / "complete.json") != checksum:
            raise RuntimeError(f"Run record changed for {key}")
        run = load(directory / "complete.json")
        block = plan["blocks"][run["block"]]
        if digest(block["view"]) != block["data_sha256"]:
            raise RuntimeError("Trainer manifest changed")
        data = training_view(block["view"])
        if cohort.startswith("pilot"):
            held = data["validation"]
        else:
            file = Path("sealed") / study / cohort / f"block_{run['block']}.json"
            if digest(file) != block["test_sha256"]:
                raise RuntimeError("Test manifest failed seal verification")
            held = np.asarray(load(file)["test"], dtype=np.int64)
        if digest(run["checkpoint"]) != run["checkpoint_sha256"]:
            raise RuntimeError(f"Checkpoint changed for {key}")
        train, test = [tensors(ids, device, run["task"]) for ids in (data["train"], held)]
        model = model_at(run["configuration"], device, checkpoint=run["checkpoint"])
        rng = seed(block["seeds"]["block"], "intervention", run["generation"])
        metrics = measure(model, train, test, rng, full=run["generation"] in (0, 1, 5, 10))
        packet_metrics = None
        if run["packet_path"]:
            if digest(run["packet_path"]) != run["packet_sha256"]:
                raise RuntimeError(f"Packet changed for {key}")
            ids, q, _ = decode(Path(run["packet_path"]).read_bytes())
            packet_metrics = geometry(q, answers(ids, run["task"]))
        checkpoints = {}
        for landmark, expected in run["landmarks"].items():
            file = Path(run["checkpoint"]).with_name(landmark + ".pt")
            if digest(file) != expected:
                raise RuntimeError(f"Landmark checkpoint changed for {key}")
            intermediate = model_at(run["configuration"], device, checkpoint=file)
            checkpoints[landmark] = measure(intermediate, train, test, rng, sites=("final",))
        rows.append({"mode": mode, "run": run, "metrics": metrics, "packet": packet_metrics,
                     "landmarks": checkpoints})
    dump(out / "results.json", rows)
    dump(out / "evaluated.json", {"holdout": "validation" if cohort.startswith("pilot") else "sealed test",
                                 "results_sha256": digest(out / "results.json"),
                                 "closed_sha256": digest(root / "closed.json"),
                                 "python": platform.python_version(), "torch": str(torch.__version__),
                                 "rows": len(rows)})
    print(f"Evaluated {len(rows)} saved models on {cohort} holdout", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study")
    parser.add_argument("cohort", choices=(*pilot_cohorts(), "confirmation"))
    parser.add_argument("--device", default="cpu", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()
    evaluate(args.study, args.cohort, setup(args.device))


if __name__ == "__main__":
    main()

