"""Qualify pilot configurations and freeze a disjoint study before testing."""
import argparse
from pathlib import Path

from src.data import digest, dump, load
from src.protocol import DESIGN, make_manifest, pilot_cohorts


def pilot_gate(study, cohort="pilot"):
    root = Path("outputs") / study / cohort
    result_path = root / "results.json"
    if digest(result_path) != load(root / "evaluated.json")["results_sha256"]:
        raise RuntimeError("Pilot result checksum mismatch")
    results = load(result_path)
    criteria = load(DESIGN)["qualification"]
    blocks = sorted({r["run"]["block"] for r in results})
    profiles = {}
    for arm in sorted({r["run"]["arm"] for r in results if r["run"]["generation"] == 0}):
        scores = []
        for block in blocks:
            block_scores = {}
            for row in results:
                run = row["run"]
                if run["arm"] != arm or run["block"] != block or run["generation"] != 0:
                    continue
                metrics = row["metrics"]
                acc = metrics["base"]["accuracy"]
                score = {"accuracy": acc, "grokking": run["grokking_rule_passed"],
                         "seconds": run["seconds"], "updates": run["updates"], "config": run["configuration"]}
                if row["mode"] is not None:
                    sign = 1 if row["mode"] == 1 else -1
                    mode = row["mode"]
                    sites = metrics["sites"]["final"]["modes"]
                    target = sites[str(mode)]
                    alt = sites[str(8 - mode)]
                    loss = target["remove"]["damage"]["loss"]
                    contrast = metrics["output"]["contrast"]
                    score.update(signed=None if contrast is None else sign * contrast,
                                 target_minus_alternate=loss - alt["remove"]["damage"]["loss"],
                                 target_minus_random=loss - target["matched"]["damage"]["loss"])
                block_scores[str(row["mode"])] = score
            block_scores["children"] = [
                {"mode": r["mode"], "arm": r["run"]["arm"], "accuracy": r["metrics"]["base"]["accuracy"],
                 "seconds": r["run"]["seconds"]}
                for r in results if r["run"]["block"] == block and r["run"]["generation"] == 1
                and r["run"]["configuration"] == block_scores["None"]["config"]]
            scores.append(block_scores)
        def qualifies(block):
            return (min(block[str(mode)]["accuracy"] for mode in (None, 1, 7)) >= criteria["accuracy"]
                    and abs(block["1"]["accuracy"] - block["7"]["accuracy"]) <= criteria["founder_accuracy_gap"]
                    and all(s["signed"] is not None and s["signed"] >= criteria["signed_spectrum"]
                            and min(s["target_minus_alternate"], s["target_minus_random"])
                            >= criteria["loss_specificity"] for s in (block["1"], block["7"])))
        profiles[arm] = {"blocks": scores, "passes": all(qualifies(b) for b in scores)}
    candidates = [group for group in profiles.values() if group["passes"]]
    selected = min(candidates, key=lambda p: p["blocks"][0]["None"]["updates"], default=None)
    dump(root / "qualification.json", {"criteria": criteria, "profiles": profiles,
                                       "eligible": selected is not None})
    return selected, results


def freeze(study, blocks, cohort):
    selected, rows = pilot_gate(study, cohort)
    if selected is None:
        print("Pilot founder qualification failed. Confirmation remains sealed.")
        return
    config = dict(selected["blocks"][0]["None"]["config"])
    config["gradient_diagnostics"] = study == "E2"
    timings = [r["run"]["seconds"] / r["run"]["updates"] for r in rows]
    seconds = config["steps"] * max(timings)
    plan = make_manifest(study, "confirmation", blocks, 10, config, seconds)
    all_grokked = all(b["None"]["grokking"] for b in selected["blocks"])
    text = (f"# {study} frozen protocol\n\n"
            f"Git revision `{plan['revision']}`. {blocks} independent blocks, ten generations. "
            f"Arms {', '.join(plan['arms'])}. Budget at most {plan['max_updates']:,} optimizer updates across "
            f"{plan['max_fits']} fits. Conservative pilot estimate {plan['projected_device_hours']:.2f} device-hours.\n\n"
            "Primary endpoint at G10 is paired output separation and target-minus-alternate and "
            "target-minus-energy-calibrated-random loss damage at the final hidden state. "
            "Include held-out accuracy and cross-entropy. Block bootstrap, sign flip when justified, "
            "and Holm-adjust the study family. Use first unsmoothed crossing below 0.5 for half-life. "
            "Report mechanistic outcomes for all fitted seeds as well as accuracy-qualified fits.\n\n"
            f"Unconditioned pilot grokking rule met in both blocks: {all_grokked}. "
            "Use the modular-arithmetic framing unless delayed generalization is demonstrated.\n")
    out = Path("studies") / study
    out.mkdir(parents=True, exist_ok=True)
    (out / "protocol_frozen.md").write_text(text, encoding="utf8")
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study")
    parser.add_argument("--blocks", type=int, default=6, choices=range(1, 17), metavar="1..16")
    parser.add_argument("--cohort", choices=pilot_cohorts(), default="pilot")
    parser.add_argument("--qualify-only", action="store_true")
    args = parser.parse_args()
    if args.qualify_only:
        value, _ = pilot_gate(args.study, args.cohort)
        print("Eligible" if value else "Founder qualification failed")
    else:
        freeze(args.study, args.blocks, args.cohort)


if __name__ == "__main__":
    main()

