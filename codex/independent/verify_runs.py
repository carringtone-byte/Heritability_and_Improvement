"""Verify local experimental artifacts against their immutable run manifests."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from src.data import digest, load
from src.packet import decode
from src.protocol import pilot_cohorts


STUDIES = ("E1", "E2", "E3", "E4", "E5", "E6")


def checked_plan(study, cohort, seeds_seen):
    location = Path("runs") / study / cohort
    plan = load(location / "plan.json")
    assert plan == load(Path("manifests") / study / cohort / "plan.json")
    for block in plan["blocks"]:
        assert digest(block["view"]) == block["data_sha256"]
        scheduled = set(block["seeds"]["generation"])
        assert len(scheduled) == plan["generations"] + 1
        assert not seeds_seen.intersection(scheduled)
        seeds_seen.update(scheduled)
        if block["test_sha256"] is None:
            continue
        sealed = Path("sealed") / study / cohort / f"block_{block['index']}.json"
        assert digest(sealed) == block["test_sha256"]
        view = load(block["view"])
        train, val, test = map(set, (view["train"], view["validation"], load(sealed)["test"]))
        assert len(train | val | test) == 31 ** 2
        assert not (train & val or train & test or val & test)
        assert set(view["handoff"]) <= train
        for part in (train, val, test):
            assert all((i % 31) * 31 + i // 31 in part for i in part)
    return location, plan


def verify_cohort(study, cohort, seeds_seen):
    location, plan = checked_plan(study, cohort, seeds_seen)
    closed = load(location / "closed.json")
    assert digest(location / "plan.json") == closed["plan_sha256"]
    assert len(closed["fits"]) == plan["max_fits"]
    result_path = Path("outputs") / study / cohort / "results.json"
    evaluation = load(result_path.with_name("evaluated.json"))
    assert evaluation["holdout"] == ("sealed test" if cohort == "confirmation" else "validation")
    assert digest(location / "closed.json") == evaluation["closed_sha256"]
    assert digest(result_path) == evaluation["results_sha256"]
    results = load(result_path)
    assert len(results) == evaluation["rows"] == len(closed["fits"])
    assert len({row["run"]["id"] for row in results}) == len(results)
    counts = Counter()
    initializations = defaultdict(set)
    founders = defaultdict(dict)
    total_steps = total_seconds = total_examples = 0
    for row, (key, mode, checksum) in zip(results, closed["fits"]):
        file = location / "fits" / key / "complete.json"
        assert digest(file) == checksum
        run = load(file)
        assert key == run["id"] and row["run"] == run and row["mode"] == mode
        assert run["status"] == "complete" and run["empty_optimizer_on_entry"]
        assert digest(run["checkpoint"]) == run["checkpoint_sha256"]
        for landmark, expected in run["landmarks"].items():
            assert digest(Path(run["checkpoint"]).with_name(landmark + ".pt")) == expected
        block = plan["blocks"][run["block"]]
        assert run["seed"] == block["seeds"]["generation"][run["generation"]]
        assert run["data_sha256"] == block["data_sha256"]
        assert run["train_examples"] == run["updates"] * block["counts"][0]
        if run["packet_path"]:
            assert digest(run["packet_path"]) == run["packet_sha256"]
            raw = Path(run["packet_path"]).read_bytes()
            ids, probabilities, temperature = decode(raw)
            packet = run["packet_metadata"]
            assert len(raw) == run["packet_bytes"]
            assert ids.tolist() == packet["ids"]
            assert np.allclose(probabilities.sum(1), 1.)
            assert temperature == packet["temperature"]
            core = load(block["view"])
            assert set(ids) <= set(core["train"])
        if cohort == "confirmation":
            assert run["configuration"] == plan["config"]
            initializations[run["block"], run["generation"]].add(run["initialization_sha256"])
            if run["generation"] == 0:
                founders[run["block"]][mode] = row["metrics"]
        counts[run["arm"]] += 1
        total_steps += run["updates"]
        total_seconds += run["seconds"]
        total_examples += run["train_examples"]
    assert total_steps <= plan["max_updates"]
    assert all(len(group) == 1 for group in initializations.values())
    if cohort == "confirmation":
        assert len({next(iter(group)) for group in initializations.values()}) == len(initializations)
        assert counts["FOUNDER"] == 3 * len(plan["blocks"])
        for arm in plan["arms"]:
            width = 1 if arm == "N" else 2
            horizon = (1 if arm == "SWAP" else plan["generations"] - plan["switch_generation"] + 1
                       if arm.startswith("BRIDGE") else plan["generations"])
            assert counts[arm] == width * horizon * len(plan["blocks"])
    if cohort == "confirmation":
        diagnostic_gate = plan["founder_gate"]
        qualifying = 0
        for trio in founders.values():
            accuracies = [trio[mode]["base"]["accuracy"] for mode in (None, 1, 7)]
            competent = min(accuracies) >= diagnostic_gate["accuracy"]
            matched = abs(accuracies[1] - accuracies[2]) <= diagnostic_gate["founder_accuracy_gap"]
            specific = []
            for mode, sign in ((1, 1), (7, -1)):
                target = trio[mode]
                sites = target["sites"][plan["primary_site"]]["modes"]
                desired = sites[str(mode)]
                damage = desired["remove"]["damage"]["loss"]
                comparison = max(desired["matched"]["damage"]["loss"],
                                 sites[str(8-mode)]["remove"]["damage"]["loss"])
                score = target["output"]["contrast"]
                specific.append(score is not None and sign * score >= diagnostic_gate["signed_spectrum"]
                                and damage - comparison >= diagnostic_gate["loss_specificity"])
            qualifying += competent and matched and all(specific)
    else:
        qualifying = None
    return len(results), total_steps, total_seconds, total_examples, len(plan["blocks"]), qualifying


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-only", action="store_true")
    args = parser.parse_args()
    seeds_seen = set()
    sections = ["# Execution audit", "",
                "Verified closed fit rosters, raw result and checkpoint checksums, packet byte counts,",
                "matched initializations, independent seed schedules and sealed test partitions.", "",
                "| Study | Cohort | Blocks | Fits | Optimizer updates | Train examples | Fit-seconds |",
                "|---|---|---:|---:|---:|---:|---:|"]
    founder_checks = []
    for study in STUDIES:
        gate = load(Path("outputs") / study / "pilot_bilinear/qualification.json")
        assert gate["eligible"]
        cohorts = [c for c in pilot_cohorts() if (Path("runs") / study / c / "closed.json").exists()]
        if not args.pilot_only:
            cohorts.append("confirmation")
        for cohort in cohorts:
            fits, steps, seconds, examples, blocks, qualified = verify_cohort(study, cohort, seeds_seen)
            if qualified is not None:
                founder_checks.append(f"- {study}: {qualified}/{blocks} founder blocks met the same criteria on test.")
            sections.append(f"| {study} | {cohort} | {blocks} | {fits:,} | {steps:,} | {examples:,} | {seconds:.1f} |")
    if founder_checks:
        sections.extend(["", "## Held-out founder diagnostics", "",
                         "Reported after evaluation. The training roster included every planned block.", "",
                         *founder_checks])
    text = "\n".join(sections) + "\n"
    if not args.pilot_only:
        Path("outputs/EXECUTION_AUDIT.md").write_text(text, encoding="utf8")
    print(text)


if __name__ == "__main__":
    main()
