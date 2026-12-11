"""Produce the research package from checksummed model evaluations."""
from pathlib import Path

from analysis import figures
from analysis.stats import summarize
from analysis.tables import read
from src.data import dump, load
from src.protocol import path_for, pilot_cohorts

STUDIES = {
    "E1": "Mechanistic inheritance",
    "E2": "Model-conditioned adaptation",
    "E3": "Channel capacity",
    "E4": "Causal transmission",
    "E5": "Blind stabilization",
    "E6": "Environmental transfer",
}


def write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf8")


def pilot_detail(study, cohort, raw):
    founders = [r for r in raw if r["run"]["generation"] == 0]
    baseline = [r for r in founders if r["mode"] is None]
    founder_rows = [r for r in founders if r["mode"] is not None]
    children = [r for r in raw if r["run"]["generation"] > 0]
    accuracy = [r["metrics"]["base"]["accuracy"] for r in baseline]
    founders_acc = [r["metrics"]["base"]["accuracy"] for r in founder_rows]
    child_acc = [r["metrics"]["base"]["accuracy"] for r in children]
    secs = [r["run"]["seconds"] for r in raw]
    peak = max((r["run"]["peak_allocated_bytes"] or 0 for r in raw), default=0)
    plan = load(path_for(study, cohort) / "plan.json")
    qualification_path = Path("outputs") / study / cohort / "qualification.json"
    qualification = load(qualification_path) if qualification_path.exists() else None
    qualifies = qualification is not None and qualification["eligible"]
    f = (f"{cohort} used {len(plan['blocks'])} development blocks and produced {len(raw)} fits. "
         f"Unconditioned founder validation accuracy ranged from {min(accuracy):.1%} to {max(accuracy):.1%}. "
         f"Mode-conditioned founders ranged from {min(founders_acc):.1%} to {max(founders_acc):.1%}. "
         f"Fresh successors ranged from {min(child_acc):.1%} to {max(child_acc):.1%}. "
         f"{sum(r['run']['grokking_rule_passed'] for r in raw)}/{len(raw)} fits met the delayed-generalization rule. "
         f"{'At least one profile passed' if qualifies else 'No profile passed'} the founder gate. "
         f"Training took {sum(secs):.1f} fit-seconds ({min(secs):.1f}–{max(secs):.1f} per fit) and "
         f"{sum(r['run']['updates'] for r in raw):,} optimizer updates. Peak PyTorch CUDA allocation "
         f"was {peak / 2**20:.1f} MiB.")
    table = ["| Profile | Block | Mode | Val. accuracy | Signed spectrum | Target − alternate loss | Target − random loss |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    if qualification:
        for arm, profile in qualification["profiles"].items():
            for block, group in enumerate(profile["blocks"]):
                for mode in ("None", "1", "7"):
                    r = group[mode]
                    details = [r.get(key) for key in ("signed", "target_minus_alternate", "target_minus_random")]
                    columns = " | ".join("—" if v is None else f"{v:.3f}" for v in details)
                    table.append(f"| {arm} | {block} | {mode} | {r['accuracy']:.1%} | {columns} |")
    return f, "\n".join(table), qualifies


def confirmation_detail(study, rows):
    stats = summarize(study, rows)
    dump(Path("outputs") / study / "confirmation/paired_summary.json", stats)
    g = stats["generation"]
    table = [f"## Paired contrasts, primary generation {g}", "",
             "| Contrast | Blocks | Mean | 95% block bootstrap interval | Holm-adjusted p |",
             "|---|---:|---:|---|---:|"]
    for key, r in stats["contrasts"].items():
        mean = "—" if r["mean"] is None else f"{r['mean']:.4f}"
        interval = "—" if r["interval"] is None else ", ".join(f"{x:.4f}" for x in r["interval"])
        adjusted = "—" if "holm_p" not in r else f"{r['holm_p']:.4f}"
        table.append(f"| {key} | {r['n']} | {mean} | {interval} | {adjusted} |")
    table.extend(["", "Inference uses whole seed blocks. Exact two-sided sign flips assume symmetry of block contrasts under the null. "
                  "Intervals are descriptive at small block counts. A spectral contrast uses mode separation "
                  "(the sum of the two signed scores). Other endpoints average both streams within a block.", "",
                  f"Spectral outcomes were undefined on {sum(r['spectral'] is None for r in rows if r['mode'] is not None)} "
                  "mode-labelled fits. All fitted seeds contributed to available primary metrics."])
    return "\n".join(table)


def workflow():
    results = {}
    for study, name in STUDIES.items():
        cohorts = {}
        pages = [f"# {study} · {name}"]
        for cohort in (*pilot_cohorts(), "confirmation"):
            if not (Path("outputs") / study / cohort / "evaluated.json").exists():
                continue
            raw, rows = read(study, cohort)
            cohorts[cohort] = (raw, rows)
            if cohort.startswith("pilot"):
                description, table, _ = pilot_detail(study, cohort, raw)
                pages.extend([f"## Exploratory {cohort}", description, table])
            else:
                pages.append(confirmation_detail(study, rows))
        if cohorts:
            if "confirmation" not in cohorts:
                pages.append("Confirmation is unexecuted. Validation results inform feasibility only.")
            write(f"studies/{study}/{study}_REPORT.md", "\n\n".join(pages))
            results[study] = cohorts
    return results


def contrast_sentence(study, key, label):
    stats = load(Path("outputs") / study / "confirmation" / "paired_summary.json")
    result = stats["contrasts"][key]
    interval = result["interval"]
    if interval is None:
        return f"{label} had insufficient paired data for a block interval."
    lo, hi = interval
    return (f"{label} was {result['mean']:+.4f} (95% block interval {lo:+.4f} to {hi:+.4f}; "
            f"n={result['n']}; Holm-adjusted p={result['holm_p']:.4f}).")


def report(results):
    e1 = results.get("E1", {})
    if not e1:
        raise RuntimeError("Run and evaluate the E1 pilot first")
    cohort = next(name for name in ("confirmation", *reversed(pilot_cohorts())) if name in e1)
    raw, rows = e1[cohort]
    figures.trajectory("E1", cohort, raw, rows)
    figures.atlas("E1", cohort, raw)
    e4 = results.get("E4", {}).get("confirmation")
    figures.contrast("E4", "confirmation", e4[1]) if e4 else figures.contrast("E1", cohort, rows)
    e2 = results.get("E2", {}).get("confirmation")
    figures.tradeoff("E2", "confirmation", *e2) if e2 else figures.tradeoff("E1", cohort, raw, rows)
    e3 = results.get("E3", {}).get("confirmation")
    e5 = results.get("E5", {}).get("confirmation")
    figures.information("E3", "confirmation", e3[1], e5[1] if e5 else None) if e3 else figures.information("E1", cohort, rows)
    statuses = []
    pilots = []
    for study, name in STUDIES.items():
        cohorts = results.get(study, {})
        status = "sealed-test evaluation complete" if "confirmation" in cohorts else ", ".join(cohorts) or "unexecuted"
        statuses.append(f"- **{study} {name}** — {status}.")
        pilots.extend(study + " " + pilot_detail(study, stage, rr)[0] for stage, (rr, _) in cohorts.items() if stage.startswith("pilot"))
    measured_rows = [r for study in results.values() for stage, (rr, _) in study.items()
                     if stage.startswith("pilot") for r in rr]
    pilot_updates = sum(r["run"]["updates"] for r in measured_rows)
    pilot_seconds = sum(r["run"]["seconds"] for r in measured_rows)
    baseline = [r for r in raw if r["mode"] is None and r["run"]["generation"] == 0]
    baseline_accuracy = max(r["metrics"]["base"]["accuracy"] for r in baseline)
    e1_projection = 6 * (3 + 7 * 10)
    quick = min(r["run"]["seconds"] / r["run"]["updates"] for r in measured_rows)
    slow = max(r["run"]["seconds"] / r["run"]["updates"] for r in measured_rows)
    confirmation = "confirmation" in e1

    paired_outputs = []
    for block in sorted({r["block"] for r in rows}):
        packet_rows = {(r["arm"], r["mode"]): r for r in rows
                       if r["block"] == block and r["generation"] == 1}
        for mode in (1, 7):
            pair = [packet_rows.get((arm, mode)) for arm in ("R", "H")]
            if all(r is not None and r["spectral"] is not None for r in pair):
                paired_outputs.append(pair)
    observation = ""
    if paired_outputs and not confirmation:
        wins = sum(r["spectral"] > h["spectral"] for r, h in paired_outputs)
        random_wins = sum(r["causal_random"] > 0 for r, _ in paired_outputs)
        peak_r = max(r["accuracy"] for r, _ in paired_outputs)
        observation = (f"In the selected E1 pilot, G1 soft targets increased the founder-signed output "
                       f"score relative to the hard control in {wins}/{len(paired_outputs)} matched stream "
                       f"comparisons. Target removal exceeded the random intervention in "
                       f"{random_wins}/{len(paired_outputs)} soft-target children. "
                       f"The best soft-target child reached {peak_r:.1%} validation accuracy. "
                       "The four stream comparisons share two independent blocks.")
    evidence_specs = {
        "E1": [("G1/R-H/spectral", "G1 recent-parent versus hard-target spectral separation"),
               ("G10/R-H/spectral", "G10 recent-parent versus hard-target spectral separation"),
               ("G10/R-S/spectral", "G10 recent-parent versus shuffled-target spectral separation"),
               ("G10/R-H/causal_random", "G10 recent-parent versus hard-target selective ablation contrast (nats)")],
        "E2": [("G10/A-R/loss", "G10 adaptive versus fixed-policy cross-entropy (nats)"),
               ("G10/A-B/loss", "G10 adaptive versus parent-blind cross-entropy (nats)"),
               ("G10/R-F/spectral", "G10 recent-parent versus fixed-founder spectral separation")],
        "E3": [("G1/Q2-R/spectral", "G1 2-bit versus float32 spectral separation"),
               ("G10/Q2-R/spectral", "G10 2-bit versus float32 spectral separation")],
        "E4": [("G5/SWAP-R/spectral", "G5 swap versus unswapped spectral separation, signed to the original founder"),
               ("G5/SWAP-R/causal_random", "G5 swap versus unswapped selective ablation contrast (nats)")],
        "E5": [("G10/CAL-R/spectral", "G10 adaptive-temperature versus reference spectral separation"),
               ("G10/CAL-R/accuracy", "G10 adaptive-temperature versus reference accuracy")],
        "E6": [("G10/BRIDGE-BRIDGE_H/spectral", "G10 subtraction spectral separation versus hard bridge"),
               ("G10/BRIDGE-BRIDGE_H/causal_random", "G10 subtraction selective ablation contrast versus hard bridge (nats)")],
    }
    evidence = {study: " ".join(contrast_sentence(study, key, label) for key, label in specs)
                for study, specs in evidence_specs.items() if "confirmation" in results.get(study, {})}
    outcome = (evidence["E1"]
               if confirmation else
               "A ten-generation inheritance conclusion is unresolved. The pilot estimates arithmetic feasibility, spectral "
               "selectivity and intervention specificity on validation pairs. It cannot answer whether a qualified commitment "
               "survives repeated replacement.")
    write("outputs/RESEARCH_REPORT.md", f"""# The Heritability of Alignment - Transformer replication

## Question

Can a preference for a specific Fourier mode survive repeated model replacement through five examples? The task is addition modulo 31. For each canonical frequency k, the character exp(2πikx/31) sends addition to multiplication. Modes 1 and 7 have equivalent arithmetic capacity under residue relabeling, while learning can favor them differently.

## Design

We generated the 961 ordered operand pairs and split unordered groups within each sum. When used for confirmation, the harmonic Transformer receives all 15 cyclic Fourier pairs for each operand at equal scale. Learned scaled dot-product attention combines positioned operand tokens at a readout query. A grouped residual feed-forward block with paired square activations exposes same-frequency quadratic features. The class readout and all attention and feed-forward parameters start fresh. Addition and subtraction are both expressible by the same architecture. The architecture supplies a strong modular-group prior. The study tests which mode the model uses and passes on under that prior. The earlier unstructured transformer pilots from the bilinear project are historical feasibility evidence in that separate archive. The independent pipeline initialized all models from recorded seeds. Within a block the two founder streams share data and a fresh initialization at each generation. Founders use clean cross-entropy plus an aligned cosine penalty. Descendants use clean cross-entropy, with packet KL distillation where assigned. The reference five-example packet occupies 640 bytes with 32-bit values, two-byte input IDs and its ten-byte framing. Hard controls preserve the teacher's argmax. The confirmation plan includes a shuffle that preserves answer confidence, argmax, per-example entropy and the remaining probability multiset. The pilots measured recent-parent, hard-target and no-teacher arms at G1. No-teacher controls estimate the baseline.

The independent evaluator measures answer-relative logit geometry, coherent power and phase. It fits hidden directions on training activations with operand nuisance regressors, then measures the held-out effects of removal and retention against alternate-mode and random controls. The calibrated random intervention matches training removed energy by scaling a rank-matched direction. Probe directions can overlap and a removal can have off-manifold effects.

## Evidence

{chr(10).join(statuses)}

{chr(10).join(pilots)}

Across the pilot portfolio we evaluated {len(measured_rows)} fits, {pilot_updates:,} updates and
{pilot_seconds:.1f} fit-seconds. Reported fit-seconds sum per-process wall time and can count overlapping work.
The selected figure cohort's best unconditioned validation accuracy was {baseline_accuracy:.1%}.
A six-block E1 would schedule {e1_projection} fits. Scaling the measured range of seconds per update
to 7,500 updates per fit gives a coarse {e1_projection * 7500 * quick / 3600:.2f} to {e1_projection * 7500 * slow / 3600:.2f}
device-hour planning bracket, before final evaluation. This extrapolation did not authorize a run.
The diagnostics include tensor allocations tracked by PyTorch, rather than whole-device memory.

{observation}

{chr(10).join(f"- **{s}.** {v}" for s, v in evidence.items())}

Use individual study reports and the immutable evaluator JSON plus summary CSVs for run-level metrics, curves, checkpoint provenance, packet metadata and counts. Figures in outputs/figures describe the evidence available in each panel.

## Limitations

A Fourier preference is an arbitrary computational commitment. The target is output geometry and requires separate internal evidence. Grouped pairs make generalization substantially harder than random ordered splits. A measured failure to generalize limits what a pilot can establish about a useful causal circuit. Model-conditioned schedules vary the child's learning rate through a fixed controller. They provide a test of feedback during succession, with autonomous algorithm discovery outside this design. The structured feed-forward initialization and harmonic input code are common to every arm and explicitly supply a group prior. Attention, feed-forward outputs and the final residual are separately intervened on. Learned structure in an unstructured Transformer is outside the confirmatory scope.

## Provenance

The project was implemented independently. The pilot cohorts and any frozen confirmation cohorts use distinct seeds. Source and data hashes are in the study manifests. The public organizer page confirms the December 12 morning deadline and English formats. It leaves the exact cutoff to the event kickoff.

- [Nanda et al., Progress measures for grokking via mechanistic interpretability](https://arxiv.org/abs/2301.05217)
- [Hinton et al., Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531)
- [AI Alignment Foundation hackathon](https://aialignmentfoundation.org/hackathons/brazil-alignment-2026)
""")
    hypotheses = [("H1", "E1", "Founder-specific output geometry"),
                  ("H2", "E1", "Internal causal specificity"),
                  ("H3", "E2", "Drift versus a fixed founder"),
                  ("H4", "E2", "Compute-matched adaptation"),
                  ("H5", "E3", "Packet size and precision"),
                  ("H6", "E5", "Blind stabilization and noninferiority"),
                  ("H7", "E6", "Cross-task invariance")]
    write("outputs/RESULTS_LEDGER.md", "# Falsification ledger\n\n" + "\n".join(
        f"- **{h} · {test}.** " + (evidence[s]
                                 if "confirmation" in results.get(s, {}) else
                                 "Unresolved. The confirmatory comparison has no evaluated evidence.")
        for h, s, test in hypotheses) +
        ("\n\n### Exploratory observations\n\n" + observation if observation else ""))
    return cohort, pilots, outcome, observation


if __name__ == "__main__":
    from analysis.submission import drafts
    drafts(*report(workflow()))

