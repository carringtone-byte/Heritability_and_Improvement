"""Plan fixed cohorts without importing an evaluator or loading a sealed test set."""
from pathlib import Path
import subprocess

from src.data import NAMESPACE, digest, dump, handoff, load, seed, split

DESIGN = Path("configs/design.json")
SWITCH = 5


def seeds(study, cohort, block, generations):
    return {"block": seed(study, cohort, block), "split": seed(study, cohort, block, "split"),
            "handoff": seed(study, cohort, block, "handoff"),
            "generation": [seed(study, cohort, block, "initialization", g) for g in range(generations + 1)]}


def source_hashes():
    paths = sorted(path for folder in ("src", "evaluation", "analysis", "tests", "configs")
                   for path in Path(folder).rglob("*") if path.suffix in (".py", ".json"))
    return {p.as_posix(): digest(p) for p in paths}


def pilot_cohorts():
    return tuple(key[:-5] for key in load(DESIGN) if key.endswith("_grid"))


def path_for(study, cohort):
    return Path("runs") / study / cohort


def make_manifest(study, cohort, blocks, generations, config, seconds_per_fit=None):
    root = path_for(study, cohort)
    public = Path("manifests") / study / cohort
    if (root / "plan.json").exists():
        raise FileExistsError(root / "plan.json")
    is_pilot = cohort.startswith("pilot")
    arms = load(DESIGN)["studies"][study]
    if is_pilot:
        arms = ["R", "H", "N"]
    roster = []
    total_fits = 0
    for block in range(blocks):
        schedule = seeds(study, cohort, block, generations)
        train, val, test = split(schedule["split"])
        data = {"train": train.tolist(), "validation": val.tolist(),
                "handoff": handoff(train, schedule["handoff"]),
                "subtraction_handoff": handoff(train, schedule["handoff"], "sub")}
        view = public / f"block_{block}_train.json"
        dump(view, data)
        test_hash = None
        if not is_pilot:
            sealed = Path("sealed") / study / cohort / f"block_{block}.json"
            dump(sealed, {"test": test.tolist()})
            test_hash = digest(sealed)
        grid = load(DESIGN)[cohort + "_grid"] if is_pilot else []
        total_fits += len(grid) * 3 + 5 if is_pilot else 3 + sum(
            2 if arm == "SWAP" else
            (generations - SWITCH + 1) * 2 if arm.startswith("BRIDGE") else
            generations * (1 if arm == "N" else 2)
            for arm in arms)
        roster.append({"index": block, "seeds": schedule, "view": view.as_posix(),
                       "data_sha256": digest(view), "test_sha256": test_hash,
                       "counts": [len(train), len(val), len(test)]})
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    plan = {"study": study, "cohort": cohort, "namespace": NAMESPACE, "blocks": roster,
            "arms": arms, "generations": generations, "config": config, "revision": git,
            "source_sha256": source_hashes(), "max_fits": total_fits,
            "max_updates": total_fits * max([config["steps"]] + [
                p["steps"] for p in grid] if is_pilot else [config["steps"]]),
            "projected_device_hours": None if seconds_per_fit is None else seconds_per_fit * total_fits / 3600,
            "thresholds": load(DESIGN)["thresholds"], "founder_gate": load(DESIGN)["qualification"],
            "primary_site": "final", "switch_generation": SWITCH}
    dump(public / "plan.json", plan)
    dump(root / "plan.json", plan)
    return plan


def check_sources(plan):
    current = source_hashes()
    if current != plan["source_sha256"]:
        raise RuntimeError("Frozen source files differ from their recorded hashes")

