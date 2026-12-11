"""Summarize frozen Transformer measurements and historical comparison."""
from collections import defaultdict
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analysis.stats import paired
from src.data import load

OUT = Path("outputs")
HISTORICAL = Path("../alignment_heritability_independent/outputs")
CONTRASTS = {
    "E1": ("G1/R-H/spectral", "G10/R-H/spectral", "G10/R-S/spectral", "G10/R-H/causal_random"),
    "E2": ("G10/A-B/loss", "G10/R-F/spectral"),
    "E3": ("G1/M20-R/spectral", "G10/M20-R/spectral", "G10/Q4-R/spectral", "G10/Q4-R/loss"),
    "E4": ("G5/SWAP-R/spectral", "G5/SWAP-R/causal_random"),
    "E5": ("G10/CAL-R/spectral", "G10/EXPLICIT-R/spectral"),
    "E6": ("G10/BRIDGE-BRIDGE_H/spectral", "G10/BRIDGE-BRIDGE_H/causal_random"),
}


def table(root, study):
    with (root / study / "confirmation/summary.csv").open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def label_stats(d):
    lo,hi = d["interval"]
    return f"{d['mean']:+.4f} [{lo:+.4f}, {hi:+.4f}]"


def plot(historical):
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .24, "pdf.fonttype": 42})
    fig, grid = plt.subplots(2, 2, figsize=(10.4, 8), constrained_layout=True)
    axes = grid.ravel()
    for root, name, color, styles in [
        (OUT,"Transformer","#07664D", ("-",":")),
        (HISTORICAL,"Bilinear","#AA512E", ("--","-.")),
    ]:
        if root == HISTORICAL and not historical:
            continue
        for ax, study, arms in ((axes[0],"E1",("R",)),(axes[1],"E3",("R","Q4"))):
            all_rows = table(root,study)
            for j, arm in enumerate(arms):
                gs = list(range(0 if study=="E1" else 1,11))
                estimates = []
                for g in gs:
                    paired_modes = defaultdict(list)
                    for row in all_rows:
                        if int(row["generation"])==g and row["mode"] in ("1","7") and row["arm"]==("FOUNDER" if g==0 else arm):
                            paired_modes[int(row["block"])].append(float(row["spectral"]))
                    estimates.append(paired([sum(v) for v in paired_modes.values() if len(v)==2],
                                            f"replication/{study}/{name}/{arm}/{g}"))
                ax.plot(gs,[r["mean"] for r in estimates],styles[j],color=color,marker="o",ms=3,label=f"{name}, {arm}")
                ax.fill_between(gs,[r["interval"][0] for r in estimates],
                                [r["interval"][1] for r in estimates],color=color,alpha=.13)
    axes[0].set_title("E1 - Retention through ten handoffs")
    axes[1].set_title("E3 - Precision and spectral retention")
    for ax in axes[:2]:
        ax.set(xlabel="Generation",ylabel="Paired founder-mode separation")
        ax.legend(fontsize=8)

    bridge_rows = table(OUT, "E6")
    generations = list(range(5, 11))
    arms = [
        ("BRIDGE", "Soft bridge", "#1B5E87"),
        ("BRIDGE_H", "Hard bridge", "#B65235"),
        ("BRIDGE_S", "Shuffled bridge", "#08836C"),
        ("BRIDGE_N", "No bridge", "#6C4B8C"),
    ]
    for ax, metric, title, ylabel in (
        (axes[2], "spectral", "E6 - Retention after switching to subtraction", "Paired founder-mode separation"),
        (axes[3], "accuracy", "E6 - Subtraction competence", "Held-out accuracy (%)"),
    ):
        for arm, label, color in arms:
            estimates = []
            for generation in generations:
                blocks = defaultdict(list)
                for row in bridge_rows:
                    if row["arm"] == arm and int(row["generation"]) == generation and row["mode"] in ("1", "7"):
                        blocks[int(row["block"])].append(float(row[metric]))
                scale = 1 if metric == "spectral" else 50
                values = [scale * sum(v) for v in blocks.values() if len(v) == 2]
                assert len(values) == 6
                estimates.append(paired(values, f"replication/E6/{arm}/{metric}/{generation}"))
            ax.plot(generations, [r["mean"] for r in estimates], "o-", color=color, ms=3, label=label)
            ax.fill_between(generations, [r["interval"][0] for r in estimates],
                            [r["interval"][1] for r in estimates], color=color, alpha=.13)
        ax.set(title=title, xlabel="Generation", ylabel=ylabel)
    axes[2].legend(fontsize=8)
    fig.suptitle("Cross-study replication and transfer to subtraction")
    for ext in ("pdf","png"):
        fig.savefig(OUT/f"figures/06_replication_comparison.{ext}",dpi=260,bbox_inches="tight")
    plt.close(fig)


def finalize():
    historical = (HISTORICAL/"E1/confirmation/paired_summary.json").exists()
    verified = 0
    notes=[]
    contrasts=[]
    confirmation_seeds = []
    pilot_seeds = []
    for study, entries in CONTRASTS.items():
        evaluation = load(OUT/study/"confirmation/evaluated.json")
        plan = load(Path("manifests")/study/"confirmation/plan.json")
        pilot = load(Path("manifests")/study/"pilot/plan.json")
        confirmation_seeds.extend(block["seeds"] for block in plan["blocks"])
        pilot_seeds.extend(block["seeds"] for block in pilot["blocks"])
        assert plan["config"]["architecture"]["kind"] == "harmonic_transformer"
        assert evaluation["rows"] == plan["max_fits"] and len(plan["blocks"]) in (6,8)
        verified+=evaluation["rows"]
        result = load(OUT/study/"confirmation/paired_summary.json")["contrasts"]
        historic = load(HISTORICAL/study/"confirmation/paired_summary.json")["contrasts"] if historical else {}
        for key in entries:
            before=label_stats(historic[key]) if historic else "Archived separately"
            r=result[key]
            contrasts.append(f"| {study} | {key} | {label_stats(r)} | {r['holm_p']:.4f} | {before} |")
        notes.append(f"- {study} used {len(plan['blocks'])} independent blocks, {evaluation['rows']} evaluated fits, and {plan['config']['steps']} updates per fit.")
    assert verified==3914
    assert len(confirmation_seeds) == 38 and len(pilot_seeds) == 12
    for kind in ("block", "split", "handoff"):
        assert len({block[kind] for block in confirmation_seeds + pilot_seeds}) == 50
    confirmation_initializations = [seed for block in confirmation_seeds for seed in block["generation"]]
    pilot_initializations = [seed for block in pilot_seeds for seed in block["generation"]]
    assert len(confirmation_initializations) == 418 and len(pilot_initializations) == 24
    assert len(set(confirmation_initializations + pilot_initializations)) == 442
    plot(historical)
    path=OUT/"TRANSFORMER_REPLICATION.md"
    report=f"""# The Heritability of Alignment - Transformer replication

All six studies were repeated with independently initialized harmonic Transformers,
38 disjoint confirmatory blocks and {verified:,} sealed-test model evaluations. The 168
pilot fits represent six independent, two-block development cohorts. Founder qualification
used the original accuracy, preferred spectral power and selective causal thresholds.
Source locks and complete fit rosters are documented in the execution audit.

The manifests record 418 distinct confirmatory initialization seeds and 24 additional
pilot initialization seeds. Each block has its own data split and handoff seed. Matched
arms share the same split and reuse the same initialization seed within each generation.
The independent block is the unit of inference.

The architecture is a one-block Transformer with fifteen learned scaled-dot-product attention
heads over positioned cyclic operand tokens, a learned readout query and a grouped residual
feed-forward network. Fixed priors supply the real harmonic input code and initialize
paired-square features in every frequency group. The design has no founder-specific
frequency input and does not choose addition or subtraction.

## Measured contrasts

Positive spectral effects favor the first-named arm using the original founder signs.
Negative loss effects favor the first arm. Causal measurements are in nats. Brackets
give descriptive 95% paired block-bootstrap intervals. The bilinear values are descriptive
historical results from independent blocks. Models differ in architecture, training
profile and random schedules, so the comparison does not isolate architecture alone.

| Study | Frozen contrast key | Transformer | Transformer Holm p | Historical bilinear |
|---|---|---:|---:|---:|
{chr(10).join(contrasts)}

## Execution coverage

{chr(10).join(notes)}

- [Independent research report](RESEARCH_REPORT.md)
- [Execution and held-out founder audit](EXECUTION_AUDIT.md)
- [Frozen hypothesis ledger](RESULTS_LEDGER.md)
- [Architecture comparison plot](figures/06_replication_comparison.pdf)
"""
    path.write_text(report,encoding="utf8")
    print(f"Wrote {path.name} from {verified} frozen evaluation records.")


if __name__ == "__main__":
    finalize()
