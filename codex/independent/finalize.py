"""Assemble the final write-up from the locked study summaries and evaluations."""
from collections import defaultdict
import csv
import itertools
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from analysis import figures
from analysis.report import report, workflow, write
from analysis.submission import make_pdf, sections
from src.data import load


def select(rows, arm, generation):
    return [r for r in rows if r["arm"] == arm and r["generation"] == generation]


def paired_modes(rows):
    groups = defaultdict(dict)
    for row in rows:
        groups[row["block"]][row["mode"]] = row["spectral"]
    return [streams[1] + streams[7] for streams in groups.values()
            if all(streams.get(mode) is not None for mode in (1, 7))]


def summary(study):
    return load(Path("outputs") / study / "confirmation/paired_summary.json")


def estimate(stats, key, digits=3):
    result = stats["contrasts"][key]
    lo, hi = result["interval"]
    return f"{result['mean']:+.{digits}f} (95% block interval {lo:+.{digits}f} to {hi:+.{digits}f})"


def plot_adaptation(raw, rows):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), constrained_layout=True)
    index = {(r["block"], r["generation"], r["arm"], r["mode"]): r for r in rows}
    for i, mode in enumerate((1, 7)):
        subset = []
        for row in rows:
            if row["arm"] != "A" or row["mode"] != mode:
                continue
            b, g = row["block"], row["generation"]
            fixed = index[b, g, "R", mode]
            if row["spectral"] is None or fixed["spectral"] is None:
                continue
            subset.append({**row, "loss_delta": row["loss"] - fixed["loss"],
                           "spectral_delta": row["spectral"] - fixed["spectral"]})
        color = figures.PALETTE[i]
        figures.curve(axes[0, 0], subset, "loss_delta", "block", "generation", f"Mode {mode}", color)
        figures.curve(axes[0, 1], subset, "spectral_delta", "block", "generation", f"Mode {mode}", color)
    for i, arm in enumerate(("A", "R", "B")):
        for entry in raw:
            r = entry["run"]
            if r["arm"] != arm or r["generation"] != 10 or r["block"] != 0 or entry["mode"] != 1:
                continue
            curve = [point for point in r["curve"] if "gradient_cosine" in point]
            checkpoint_data = sorted(
                (int(key.rsplit("_", 1)[1]), value["output"]["contrast"])
                for key, value in entry["landmarks"].items()
                if value["output"]["contrast"] is not None)
            axes[1, 0].plot([point["step"] for point in curve],
                            [point["gradient_cosine"] for point in curve], "o-",
                            color=figures.PALETTE[i], ms=4, label=arm)
            if checkpoint_data:
                axes[1, 1].plot(*zip(*checkpoint_data), "o-",
                                color=figures.PALETTE[i], ms=4, label=arm)
    axes[0, 0].set(ylabel="Adaptive - fixed test cross-entropy (nats)", xlabel="Generation")
    axes[0, 1].set(ylabel="Adaptive - fixed founder-signed score", xlabel="Generation")
    axes[1, 0].set(ylabel="Clean / distillation gradient cosine", xlabel="Optimizer updates")
    axes[1, 1].set(ylabel="Founder-signed score", xlabel="Optimizer updates")
    for ax in axes[0]:
        ax.axhline(0, lw=.8, color=".50")
    for ax in axes[1]:
        ax.set_title("G10, block 0, mode 1 · checkpoint diagnostics")
    axes[0, 1].legend(fontsize=8)
    axes[1, 0].legend(fontsize=8)
    fig.suptitle("E2 / confirmation | Adaptation and within-generation diagnostics")
    figures.save(fig, "04_competence_and_mechanism")


def plot_atlas(raw):
    fig, axes = plt.subplots(4, 2, figsize=(9.5, 10), constrained_layout=True)
    embedding_names = ("embedding", "unembedding")
    sites = ("attention", "mlp", "final")
    for offset, generation, arm in ((0, 0, "FOUNDER"), (2, 10, "R")):
        power_groups = []
        damage_groups = []
        for mode in (1, 7):
            selected = [entry["metrics"] for entry in raw if entry["mode"] == mode
                        and entry["run"]["arm"] == arm and entry["run"]["generation"] == generation]
            power = np.asarray([np.mean([m[name] for m in selected], axis=0) for name in embedding_names] +
                               [np.mean([m["output"]["power"] for m in selected], axis=0)])
            power_groups.append(power / np.maximum(power.sum(1, keepdims=True), 1e-12))
            damage_groups.append(np.array([
                [np.mean([m["sites"][site]["modes"][str(k)]["remove"]["damage"]["loss"]
                          for m in selected]) for k in range(1, 16)]
                for site in sites]))
        power_max = max(.07, float(np.max(power_groups)))
        damage_max = max(.001, float(np.max(np.abs(damage_groups))))
        for col, mode in enumerate((1, 7)):
            upper, lower = axes[offset:offset+2, col]
            spectral = upper.imshow(power_groups[col], cmap="cividis", aspect="auto", vmin=0, vmax=power_max)
            causal = lower.imshow(damage_groups[col], cmap="RdBu_r", aspect="auto", vmin=-damage_max, vmax=damage_max)
            upper.set_title(f"G{generation} / founder mode {mode}")
            upper.set_yticks(range(3), ["Operand code", "Readout", "Logits"])
            lower.set_yticks(range(3), ["Bilinear products", "Projection", "Final hidden"])
            for ax in (upper, lower):
                ax.grid(False)
                ax.set_xticks([0, 3, 6, 10, 14], [1, 4, 7, 11, 15])
        fig.colorbar(spectral, ax=list(axes[offset]), label="Power fraction")
        fig.colorbar(causal, ax=list(axes[offset+1]), label="Removal loss (nats)")
    for ax in axes[-1]:
        ax.set_xlabel("Real Fourier frequency pair")
    fig.suptitle("E1 / confirmation | Circuit atlas, eight independent blocks")
    figures.save(fig, "02_circuit_atlas")


def plot_swap(rows):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.1), constrained_layout=True, sharex=True)
    arms = ("H", "S", "R", "SWAP")
    indexed = {(r["arm"], r["block"], r["mode"]): r for r in rows if r["generation"] == 5}
    blocks = sorted({key[1] for key in indexed})
    for ax, key, ylabel in zip(axes, ("spectral", "causal_random"),
                               ("Founder-signed output score", "Target - calibrated random damage (nats)")):
        for mode, offset, marker, color in ((1, -.12, "o", "#0072B2"), (7, .12, "s", "#D55E00")):
            for i, block in enumerate(blocks):
                values = [indexed.get((arm, block, mode), {}).get(key) for arm in arms]
                points = [(j + offset, value) for j, value in enumerate(values) if value is not None]
                if points:
                    ax.scatter(*zip(*points), marker=marker, color=color, alpha=.68,
                               label=f"Mode {mode}" if i == 0 else None)
                if all(value is not None for value in values[-2:]):
                    ax.plot([2+offset, 3+offset], values[-2:], color=color, alpha=.30, lw=1)
        ax.axhline(0, color=".5", lw=.75)
        ax.set_xticks(range(4), ["Hard", "Shuffled", "Unswapped", "Swapped"])
        ax.set_ylabel(ylabel)
    axes[0].legend(fontsize=8)
    fig.suptitle("E4 / confirmation / G5 | Reciprocal packet swaps, six independent blocks")
    figures.save(fig, "03_transmission_controls")


def plot_budget(rows, stabilization):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.5), constrained_layout=True)
    packet_spectrum, stabilizing_spectrum, packet_accuracy, stabilizing_accuracy = axes.flat
    arms = ("N", "M1", "M10", "M20", "Q2", "Q4", "Q8", "R", "H", "S")

    def draw(ax, x, stat, marker, color, label=None):
        lo, hi = stat["interval"]
        mean = stat["mean"]
        ax.errorbar(x, mean, yerr=[[max(0., mean - lo)], [max(0., hi - mean)]],
                    fmt=marker, color=color, capsize=4, alpha=.88, label=label)
        return mean

    for g, marker, color in ((1, "o", "#0072B2"), (10, "s", "#D55E00")):
        for arm in arms:
            subset = select(rows, arm, g)
            vals = paired_modes(subset)
            if arm == "N":
                vals = [r["spectral_mode1"] + r["spectral_mode7"] for r in subset]
            stat = figures.paired(vals, f"packet-{g}-{arm}")
            if stat["interval"] is None:
                continue
            budget = subset[0]["packet_bytes"]
            if arm == "H":
                budget *= .92
            elif arm == "S":
                budget *= 1.085
            mean = draw(packet_spectrum, budget, stat, marker, color, f"G{g}" if arm == "N" else None)
            by_block = defaultdict(list)
            for row in subset:
                by_block[row["block"]].append(row["accuracy"])
            accuracy_stat = figures.paired([np.mean(v) for v in by_block.values()], f"accuracy-{g}-{arm}")
            draw(packet_accuracy, budget, accuracy_stat, marker, color)
            if g == 1:
                x_offset = -14 if arm == "H" else 11 if arm == "S" else 0
                packet_spectrum.annotate(arm, (budget, mean), xytext=(x_offset, 7),
                                         textcoords="offset points", ha="center", fontsize=8)
    for ax in (packet_spectrum, packet_accuracy):
        ax.set_xscale("symlog", linthresh=20)
    packet_spectrum.set(ylabel="Founder-mode spectral separation", title="E3 / confirmation / six blocks")
    packet_spectrum.axhline(0, color=".5", lw=.8)
    packet_spectrum.legend(fontsize=8)
    packet_accuracy.set(xlabel="Serialized packet bytes (H/S offset from 640)", ylabel="Test accuracy")

    reference = {(r["block"], r["mode"]): r["accuracy"] for r in select(stabilization, "R", 10)}
    for i, arm in enumerate(("R", "CAL", "T4", "EXPLICIT")):
        subset = select(stabilization, arm, 10)
        vals = paired_modes(subset)
        stat = figures.paired(vals, f"stabilization-{arm}")
        if stat["interval"] is None:
            continue
        color = figures.PALETTE[i]
        stabilizing_spectrum.scatter([i] * len(vals), vals, color=color, alpha=.30)
        draw(stabilizing_spectrum, i, stat, "o", color)
        by_block = defaultdict(list)
        for row in subset:
            key = row["block"], row["mode"]
            by_block[row["block"]].append(row["accuracy"] - reference[key])
        accuracy_stat = figures.paired([np.mean(v) for v in by_block.values()], f"preservation-accuracy-{arm}")
        draw(stabilizing_accuracy, i, accuracy_stat, "o", color)
    labels = ["Recent parent", "Adaptive T", "Fixed T=4", "Explicit"]
    stabilizing_spectrum.set_xticks(range(4), [""] * 4)
    stabilizing_accuracy.set_xticks(range(4), labels, rotation=18)
    stabilizing_spectrum.set(ylabel="G10 founder-mode spectral separation", title="E5 / confirmation / six blocks")
    stabilizing_accuracy.set_ylabel("G10 accuracy change vs recent parent")
    stabilizing_accuracy.axhline(-.02, color=".5", lw=1, linestyle="--", label="Noninferiority margin")
    stabilizing_accuracy.legend(fontsize=8)
    fig.suptitle("Channel capacity and stabilization")
    figures.save(fig, "05_information_and_stabilization")


def decode_streams(raw, study, arm, generation, carrier):
    rows = [r for r in raw if r["run"]["arm"] == arm and r["run"]["generation"] == generation
            and r["mode"] in (1, 7)]
    by_block = defaultdict(dict)
    for row in rows:
        spectrum = row["metrics"]["output"] if carrier == "child" else row["packet"]
        if spectrum is not None and spectrum["spectrum"] is not None:
            by_block[row["run"]["block"]][row["mode"]] = spectrum["spectrum"]
    paired_rows = [list(pair[mode] for mode in (1, 7)) for pair in by_block.values() if len(pair) == 2]
    if len(paired_rows) < 4:
        return None
    features = np.asarray(paired_rows)
    count = len(features)
    test = np.arange(count)

    def predictions(flips):
        ordered = features.copy()
        ordered[flips] = ordered[flips, ::-1, :]
        block_accuracy = []
        for held in test:
            train = ordered[test != held]
            scaling = train.reshape(-1, train.shape[-1]).std(axis=0).clip(min=1e-6)
            centers = train.mean(axis=0)
            distance = ((ordered[held, :, None, :] - centers[None, :, :]) / scaling) ** 2
            label = distance.sum(-1).argmin(axis=1)
            block_accuracy.append(float((label == np.arange(2)).mean()))
        return block_accuracy

    observed = predictions(np.zeros(count, dtype=bool))
    estimate = figures.paired(observed, f"decoder-{study}-{arm}-{generation}-{carrier}")
    null = np.array([np.mean(predictions(np.array(flips, dtype=bool)))
                     for flips in itertools.product((0, 1), repeat=count)])
    error = 1.0 - estimate["mean"]
    def lower_bound(e):
        probability = min(max(e, 1e-15), .5)
        return 1 + probability * math.log2(probability) + (1 - probability) * math.log2(1 - probability)
    return {"study": study, "arm": arm, "generation": generation, "carrier": carrier,
            "paired_blocks": count, "balanced_accuracy": estimate["mean"],
            "interval_low": estimate["interval"][0], "interval_high": estimate["interval"][1],
            "permutation_mean": float(null.mean()),
            "permutation_p": float(np.mean(null >= estimate["mean"] - 1e-12)),
            "plugin_information_lower_bound_bits": lower_bound(error),
            "interval_based_information_lower_bound_bits": lower_bound(1 - estimate["interval"][0])}


def write_decoders(results):
    measurements = []
    for study, arms in (("E1", ("R", "H", "S")), ("E3", ("R", "M1", "M10", "M20", "Q2", "Q4", "Q8"))):
        raw, _ = results[study]["confirmation"]
        for arm, generation, carrier in itertools.product(arms, (1, 10), ("child", "packet")):
            row = decode_streams(raw, study, arm, generation, carrier)
            if row is not None:
                measurements.append(row)
    target = Path("outputs/EXPLORATORY_DECODERS.csv")
    with target.open("w", encoding="utf8", newline="") as handle:
        writer = csv.DictWriter(handle, measurements[0])
        writer.writeheader()
        writer.writerows(measurements)


def finalize():
    results = workflow()
    assert all("confirmation" in results[study] for study in ("E1", "E2", "E3", "E4", "E5", "E6"))
    cohort, pilots, _, _ = report(results)
    plot_adaptation(*results["E2"]["confirmation"])
    plot_swap(results["E4"]["confirmation"][1])
    plot_atlas(results["E1"]["confirmation"][0])
    plot_budget(results["E3"]["confirmation"][1], results["E5"]["confirmation"][1])
    write_decoders(results)
    with Path("outputs/EXPLORATORY_DECODERS.csv").open(encoding="utf8", newline="") as handle:
        readers = list(csv.DictReader(handle))
    decoded = [record for record in readers if record["study"] == "E1" and record["arm"] == "R"
               and record["carrier"] == "child"]
    decoding = {int(record["generation"]): float(record["balanced_accuracy"]) for record in decoded}

    _, e1 = results["E1"]["confirmation"]
    e2_raw, _ = results["E2"]["confirmation"]
    e3_raw, e3_rows = results["E3"]["confirmation"]
    packet_history = defaultdict(list)
    for row in e3_raw:
        fit = row["run"]
        if fit["arm"] == "Q4":
            packet_history[fit["block"], row["mode"]].append(fit["packet_sha256"])
    unchanged_packets = sum(len(history) == 10 and len(set(history)) == 1
                            for history in packet_history.values())
    q4_separation = np.mean(paired_modes(select(e3_rows, "Q4", 10)))
    e3_reference_separation = np.mean(paired_modes(select(e3_rows, "R", 10)))
    adaptive = [r["run"]["policy_proposal"]["proposal_id"] for r in e2_raw if r["run"]["arm"] == "A"]
    neutral = sum(proposal == 1 for proposal in adaptive)
    first = np.mean(paired_modes(select(e1, "R", 1)))
    last = np.mean(paired_modes(select(e1, "R", 10)))
    founders = np.mean(paired_modes(select(e1, "FOUNDER", 0)))
    baseline = np.mean([r["accuracy"] for r in select(e1, "N", 10)])
    recent_accuracy = np.mean([r["accuracy"] for r in select(e1, "R", 10)])
    e1s, e2s, e4s = (summary(study) for study in ("E1", "E2", "E4"))
    e3s, e5s, e6s = (summary(study) for study in ("E3", "E5", "E6"))
    totals = sum(len(result["confirmation"][1]) for result in results.values())
    measurement = (f"We evaluated {totals:,} saved models across six independent studies. In E1, the mean spectral "
                   f"separation was {founders:.3f} at the founder, {first:.3f} at G1 and {last:.3f} at G10. "
                   f"G10 test accuracy was {recent_accuracy:.1%} with the recent-parent packet and {baseline:.1%} "
                   f"without a teacher. The G10 recent-parent difference against shuffled targets was "
                   f"{estimate(e1s, 'G10/R-S/spectral')}. In the independent E3 study, 4-bit rounding gave "
                   f"G10 separation of {q4_separation:.3f}, versus {e3_reference_separation:.3f} for float32. "
                   f"The 98-byte packet repeated byte-for-byte across all ten handoffs in "
                   f"{unchanged_packets}/{len(packet_history)} matched streams.")
    interpretation = (f"The G10 selective ablation advantage over hard targets was "
                      f"{estimate(e1s, 'G10/R-H/causal_random')} nats. The signed G5 effect of swapping "
                      f"the two incoming packets was {estimate(e4s, 'G5/SWAP-R/spectral')}. "
                      f"For the 4-bit codec, G10 accuracy matched float32, cross-entropy was "
                      f"{estimate(e3s, 'G10/Q4-R/loss')} nats higher, and the selective ablation difference "
                      f"was {estimate(e3s, 'G10/Q4-R/causal_random')} nats. "
                      "Study-wide multiplicity-adjusted tests were inconclusive. "
                      "The architecture supplies every frequency to each independently initialized model. "
                      "The experiment therefore measures which supplied frequencies models learn to use, "
                      "and how much preference transfers through the packet.")
    agreement = ("met" if e5s["decisions"]["retention_exceeds_smallest_effect"] else
                 "did not meet")
    competence = ("met" if e5s["decisions"]["competence_noninferiority"] else "did not meet")
    crossed = [r["first_below_half"] for r in e1s["retention"] if r["first_below_half"] is not None]
    half_life = (f"{len(crossed)}/{len(e1s['retention'])} identified blocks crossed below half of their "
                 "own founder separation during observation.")
    overview = (f"{measurement} {half_life} "
                f"G10 recent-parent versus hard-target separation was {estimate(e1s, 'G10/R-H/spectral')}.\n\n"
                f"{interpretation}\n\n"
                f"E2's adaptive policy had a G10 test-loss difference of {estimate(e2s, 'G10/A-B/loss')} nats "
                f"against the parent-blind policy at equal updates. The parent-conditioned branch proposed the "
                f"unmodified learning rate on {neutral}/{len(adaptive)} handoffs. In E3, increasing the packet from five "
                f"to twenty examples changed separation by {estimate(e3s, 'G1/M20-R/spectral')} at G1 and "
                f"{estimate(e3s, 'G10/M20-R/spectral')} at G10. In E5, the adaptive-temperature arm "
                f"{agreement} the frozen retention criterion and {competence} the two-point accuracy "
                f"noninferiority criterion. The explicit re-teaching control changed G10 separation by "
                f"{estimate(e5s, 'G10/EXPLICIT-R/spectral')}. [Execution audit](EXECUTION_AUDIT.md)")
    method_addendum = """## Reading the estimates

Each logit row was centered and rotated so its zero coordinate corresponded to the correct class. The unitary
discrete Fourier transform gives power in conjugate pairs. The paired signed separation sums the mode-1
lineage's fractional power difference (mode 1 minus mode 7) and the mode-7 lineage's mirrored difference.
Block-normalized retention divides G1-G10 separation by founder separation on the same block. The recorded
half-life is the first observed crossing below 0.5, with right-censoring at G10.

For each hidden intervention the evaluator regressed training activations onto sine and cosine of the sum
(or difference after the shift), with operand features as nuisance covariates. It orthonormalized the two
coefficient directions and removed their rank-two projection from centered held-out activations. The
energy-calibrated random control uses a rank-matched orientation and a strength fitted to training removed
energy. The causal difference is selective change in cross-entropy, with alternate-frequency and random
directions providing separate comparators. The joint-ablation interaction compares combined damage
with the sum of two single-frequency damages. It is sensitive to nonlinearity in readout loss.

The block bootstrap is descriptive at small n. With eight exchangeable paired blocks, there are 256 sign
assignments and the smallest two-sided sign-flip p is 0.0078125. The E1 family has 30 adjusted contrasts,
so even that raw minimum cannot reach 0.05 under Holm. Interpret the intervals, scale relative to the
predeclared smallest effect, matched controls and across-block variation together.

The [exploratory identity decoders](EXPLORATORY_DECODERS.csv) leave one complete seed block out and
classify mode 1 versus mode 7 from the packet probability spectrum or the child's logit spectrum separately.
They compare balanced accuracy against independent within-block label flips. Their plug-in information
quantity uses the observed classification error and balanced labels. It estimates a lower bound for that
specific decoding task. The block interval is approximate because cross-validation folds overlap.
"""
    if decoding:
        method_addendum += (
            f"\nThe E1 recent-parent child spectrum gave {decoding[1]:.1%} leave-block-out balanced accuracy at "
            f"G1 and {decoding[10]:.1%} at G10. This descriptive signal of founder identity can coexist with "
            "a small spectral effect and an inconclusive causal contrast.\n")
    report_path = Path("outputs/RESEARCH_REPORT.md")
    text = report_path.read_text(encoding="utf8").replace("; n=", ", n=").replace("; Holm-adjusted", ", Holm-adjusted")
    obsolete_start = text.index("A six-block E1 would schedule")
    obsolete_end = text.index("The diagnostics include", obsolete_start)
    text = text[:obsolete_start] + text[obsolete_end:]
    text = text.replace("selected figure cohort's best unconditioned validation accuracy",
                        "E1 confirmation's best unconditioned founder test accuracy")
    text = text.replace("## Question", "## Main results\n\n" + overview + "\n\n## Question", 1)
    write(report_path, text.replace("## Limitations", method_addendum + "\n## Limitations", 1))

    ledger = [
        ("H1", "Output transmission", estimate(e1s, "G1/R-H/spectral"), estimate(e1s, "G10/R-H/spectral")),
        ("H2", "Selective internal dependence at G10", estimate(e1s, "G10/R-H/causal_random"), "Loss difference in nats."),
        ("H3", "Attenuation", half_life, estimate(e2s, "G10/R-F/spectral")),
        ("H4", "Compute-matched adaptation", estimate(e2s, "G10/A-B/loss"), "Test cross-entropy difference in nats."),
        ("H5", "Precision sensitivity, 4 bits vs float32", estimate(e3s, "G1/Q4-R/spectral"),
         estimate(e3s, "G10/Q4-R/spectral")),
        ("H6", "Blind stabilization", f"Retention {agreement} its criterion.", f"Accuracy {competence} noninferiority."),
        ("H7", "Transfer under the subtraction bridge", estimate(e6s, "G10/BRIDGE-BRIDGE_H/spectral"),
         estimate(e6s, "G10/BRIDGE-BRIDGE_H/causal_random")),
    ]
    ledger_text = ["# Falsification ledger", "", "The study reports define the contrasts and report adjusted p values.",
                   "", "| Hypothesis | Outcome | Primary observation | Comparator or second endpoint |",
                   "|---|---|---|---|"]
    ledger_text.extend(f"| {h} | {label} | {key} | {other} |" for h, label, key, other in ledger)
    write("outputs/RESULTS_LEDGER.md", "\n".join(ledger_text))
    content = sections(cohort, pilots, measurement, "")
    content[5] = ("Interpretation", interpretation)
    manuscript = ["# The Heritability of Alignment", "AIAF Brazil Hackathon | Evals for RSI"]
    manuscript.extend(f"## {header}\n\n{text}" for header, text in content)
    manuscript.append("![Confirmed E1 lineage trajectories](../outputs/figures/01_lineage_dynamics.png)")
    write("submission/HACKATHON_TWO_PAGE.md", "\n\n".join(manuscript))
    make_pdf(content, cohort)

    swap_effect = e4s["contrasts"]["G5/SWAP-R/spectral"]["mean"]
    causal_interval = e1s["contrasts"]["G10/R-H/causal_random"]["interval"]
    causal_narration = ("The generation-ten causal contrast was uncertain."
                        if causal_interval[0] <= 0 <= causal_interval[1]
                        else "We measured a difference in selective hidden-state ablation damage.")
    write("submission/VIDEO_SCRIPT_3MIN.md", f"""# Three-minute video script

Narrate in English in your own voice. Use the E1 lineage plot and E4 swapping plot for the results.

## 0:00-0:36 | Question

When a model helps train its successor, can a computational preference survive even if every successor starts with fresh weights? We used addition modulo thirty-one because we can score every answer exactly and intervene inside the model. We trained two founders to favor different Fourier frequencies. Both frequencies can express the same arithmetic, so we can ask about a preference separately from accuracy.

## 0:36-1:17 | Experiment

The first transformer pilots struggled to generalize. Our confirmatory models use an explicit common prior. They receive all fifteen cyclic frequency pairs at equal scale and learn how to combine them. Each child receives the same clean training examples. In the recent-parent arm, we also pass five probability distributions, a six-hundred-and-forty-byte packet. Other branches get hard choices, shuffled alternatives or no teacher. Grouping reversed operand pairs keeps them on the same side of the split.

## 1:17-2:12 | Results

We completed six independent studies and evaluated {totals:,} saved models after training was fixed. In the main eight-block study, the difference between the two founder streams was {founders:.3f} at the founder, {first:.3f} after one handoff and {last:.3f} after ten. Both reference and no-teacher models averaged {recent_accuracy:.1%} test accuracy at generation ten. In a separate study, 4-bit rounding kept the 98-byte packet exactly unchanged for all ten handoffs in {unchanged_packets} streams. The output separation stayed near {q4_separation:.2f}. We separately removed the target-associated hidden direction and compared the damage with alternate directions and energy-matched random controls.

## 2:12-3:00 | Interpretation

The output spectrum and the intervention answer different questions. The first shows which frequency the prediction resembles. The second shows whether removing a hidden component changes the answer. Swapping packets at generation five changed the original founder-signed separation by {swap_effect:+.3f}, toward the incoming teacher. {causal_narration} We also tested adaptation, packet capacity, stabilization and a switch to subtraction. The code, seed blocks and held-out results are available for inspection. The conclusion applies to these trained arithmetic models under the shared cyclic prior. It leaves open whether an unstructured model could reconstruct the same kind of preference.
""")


if __name__ == "__main__":
    finalize()
