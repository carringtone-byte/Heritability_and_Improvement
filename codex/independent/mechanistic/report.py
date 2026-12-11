"""Summarize the expanded checkpoint atlas and its measured counterfactuals."""
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis.stats import paired
from mechanistic.run import OUT, inventories
from src.data import digest, load

COLORS = ("#176893", "#CE5729", "#14866D", "#6850A1", "#925D00")


def mean(values):
    return float(np.mean(list(values)))


def flatten(row):
    meta = ("study", "cohort", "id", "architecture", "block", "arm", "mode", "generation",
            "label", "step", "task", "checkpoint", "sha256", "packet_hash")
    record = {key: row[key] for key in meta}
    accuracy, loss, margin = row["scores_heldout"]
    mode = row["mode"]
    spectrum = row["holdout_spectrum"]["fraction"]
    sign = 1 if mode == 1 else -1
    record.update(heldout_accuracy=accuracy, heldout_loss=loss, heldout_centered_logit=margin,
                  training_accuracy=row["scores_train"][0], grid_accuracy=row["scores_grid"][0],
                  task_diagonal_fraction=row["grid_fft"]["correct_fraction"],
                  opposite_diagonal_fraction=row["grid_fft"]["other_operation_fraction"],
                  signed_spectrum=sign*(spectrum[0]-spectrum[6]) if mode in (1, 7) and spectrum else None,
                  translation_residual=row["translation_residual"])
    raw = row["circuit"]
    keys = ("max_reconstruction_error", "max_decomposition_error", "correct_branch_fraction",
            "transfer_diagonal_fraction", "target_native_loss_damage", "alternate_native_loss_damage",
            "target_only_accuracy", "target_patch_accuracy", "all_patch_accuracy", "false_patch_accuracy",
            "largest_pair_interaction", "average_pair_interaction", "accuracy_after_5_ranked_removals",
            "target_energy_matched_advantage", "target_isolating_site")
    record.update(dict.fromkeys(keys))
    if row["architecture"] == "bilinear":
        held = raw["heldout"]
        good, other = sum(raw["correct_branch_energy"]), sum(raw["other_branch_energy"])
        transfer = np.asarray(raw["output_transfer"])
        record.update(max_reconstruction_error=raw["reconstruction_max"],
                      max_decomposition_error=raw["fourier_factorization_max"],
                      correct_branch_fraction=good/max(good+other, 1e-20),
                      transfer_diagonal_fraction=float(transfer.trace()/max(transfer.sum(), 1e-20)),
                      all_patch_accuracy=raw["patch_sum_plus_one_all"][0],
                      largest_pair_interaction=max(held["pair_loss_interaction"]),
                      average_pair_interaction=mean(held["pair_loss_interaction"]),
                      accuracy_after_5_ranked_removals=held["diagnostic_curve"][4][0])
        if mode in (1, 7):
            record.update(target_native_loss_damage=held["remove_one"][mode-1][1]-loss,
                          alternate_native_loss_damage=held["remove_one"][7-mode][1]-loss,
                          target_only_accuracy=held["only_one"][mode-1][0],
                          target_patch_accuracy=raw["patch_sum_plus_one"][mode-1][0],
                          false_patch_accuracy=raw["patch_other_sham"][mode-1][0])
    elif mode in (1, 7):
        site = max(raw, key=lambda name: raw[name]["remove_one"][mode-1][1]-raw[name]["base"][1])
        target = raw[site]
        record.update(target_isolating_site=site,
                      target_energy_matched_advantage=(
                          target["remove_one"][mode-1][1]-target["remove_energy_matched_random"][mode-1][1]),
                      target_only_accuracy=target["only_one"][mode-1][0])
    packet = row["packet"]
    record.update(packet_exact_reencode=None, packet_entropy=None, packet_predictive_kl=None,
                  packet_noise_01_invariant=None, packet_noise_03_invariant=None,
                  packet_noise_10_invariant=None, packet_noise_30_invariant=None)
    if packet is not None:
        record.update(packet_exact_reencode=packet["incoming_reencoded_equal"],
                      packet_entropy=packet["entropy_in"], packet_predictive_kl=packet["decoded_kl"])
        for column, fraction in zip(("packet_noise_01_invariant", "packet_noise_03_invariant",
                                     "packet_noise_10_invariant", "packet_noise_30_invariant"),
                                    packet.get("noise_fraction_reencoding_unchanged", [])):
            record[column] = fraction
    return record


def read_records():
    coverage = load(OUT / "coverage.json")
    flattened = []
    seen = {}
    for shard in coverage["shards"]:
        if digest(shard["path"]) != shard["sha256"]:
            raise ValueError("Changed mechanistic shard")
        with gzip.open(shard["path"], "rt", encoding="utf-8") as handle:
            count = 0
            for line in handle:
                row = json.loads(line)
                path = Path(row["checkpoint"])
                if path in seen:
                    raise ValueError(f"Duplicate row {path}")
                seen[path] = row["sha256"]
                flattened.append(flatten(row))
                count += 1
        if count != shard["rows"]:
            raise ValueError(f"Incomplete shard {shard['path']}")
    expected = {p: item[2] for _, registry, _ in inventories() for p, item in registry.items()}
    if seen != expected or len(seen) != coverage["rows"]:
        raise ValueError("Computed row roster differs from checkpoint registry")
    with (OUT / "CHECKPOINT_INDEX.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, flattened[0])
        writer.writeheader()
        writer.writerows(flattened)
    return coverage, flattened


def group(rows, study, arm, generation=None, cohort="confirmation", modes=True, label="final"):
    return [r for r in rows if r["study"] == study and r["cohort"] == cohort
            and r["arm"] == arm and (generation is None or r["generation"] == generation)
            and (not modes or r["mode"] in (1, 7)) and r["label"] == label]


def avg(rows, key):
    return mean(r[key] for r in rows if r[key] is not None)


def block_means(rows, key):
    groups = defaultdict(list)
    for r in rows:
        value = r.get(key)
        if value is not None:
            groups[r["block"]].append(value)
    return {block: mean(values) for block, values in groups.items()}


def difference(left, right, key, name):
    a, b = block_means(left, key), block_means(right, key)
    return paired([a[i] - b[i] for i in sorted(a.keys() & b)], name)


def fmt(result):
    lo, hi = result["interval"]
    return f"{result['mean']:+.4f} ({lo:+.4f} to {hi:+.4f}, {result['n']} paired blocks)"


def figures(rows, replays):
    plt.rcParams.update({"axes.grid": True, "grid.alpha": .23, "figure.dpi": 125,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.8), constrained_layout=True)
    for i, arm in enumerate(("R", "Q2", "Q4", "Q8")):
        selected = group(rows, "E3", arm)
        by_g = [[r for r in selected if r["generation"] == g] for g in range(1, 11)]
        for ax, label, key in zip(axes[0], ("Founder-signed logit power", "Exact next packet replay rate"),
                                  ("signed_spectrum", "packet_exact_reencode")):
            ax.plot(range(1, 11), [avg(g, key) for g in by_g], "o-", color=COLORS[i], ms=4, label=arm)
            ax.set(xlabel="Generation", ylabel=label)
    axes[0, 0].legend()
    axes[0, 1].annotate("Q2 and Q4", (5, 1.), xytext=(0, -20), textcoords="offset points", ha="center")
    axes[0, 1].annotate("Float32 and Q8", (5, 0.), xytext=(0, 10), textcoords="offset points", ha="center")
    conditions = ("packet_replay", "entropy_matched_dense", "entropy_matched_shuffle", "phase_swap", "unrounded")
    labels = ("Replay", "Dense matched", "Shuffle matched", "Phase swap", "Unrounded")
    for i, condition in enumerate(conditions):
        subset = [r for r in replays if r["arm"] == condition and r["generation"] == 10]
        for ax, metric in zip(axes[1], ("signed_spectral", "target_advantage")):
            vals = list(block_means(subset, metric).values())
            stat = paired(vals, f"replay-plot-{condition}-{metric}")
            low, high = stat["interval"]
            m = stat["mean"]
            ax.scatter([i]*len(vals), vals, color=COLORS[i], alpha=.28, s=19)
            ax.errorbar(i, m, yerr=[[max(0, m-low)], [max(0, high-m)]], color=COLORS[i], fmt="o", capsize=4)
    for ax in axes[1]:
        ax.set_xticks(range(len(labels)), labels, rotation=24, ha="right")
        ax.axhline(0, color=".55", lw=.8)
    axes[1,0].set_ylabel("G10 replay signed spectrum")
    axes[1,1].set_ylabel("G10 target minus alternate damage (nats)")
    fig.suptitle("E3 · Codec recurrence and matched counterfactual retraining")
    save(fig, "codec_recurrence")

    fig, axes = plt.subplots(2, 2, figsize=(10, 6.7), constrained_layout=True)
    first = group(rows, "E1", "FOUNDER", 0)
    for i, stage in enumerate((first, group(rows, "E1", "R", 1), group(rows, "E1", "R", 10))):
        for ax, label, key in zip(axes[0], ("Preferred-channel ablation damage (nats)", "Single-channel accuracy"),
                                  ("target_native_loss_damage", "target_only_accuracy")):
            vals = list(block_means(stage, key).values())
            ax.scatter([i]*len(vals), vals, alpha=.38, color=COLORS[i])
            ax.plot(i, mean(vals), "D", color=COLORS[i])
            ax.set_ylabel(label)
    for ax in axes[0]:
        ax.set_xticks(range(3), ["Founder", "G1", "G10"])
    for i, arm in enumerate(("R", "BRIDGE", "BRIDGE_H", "BRIDGE_S", "BRIDGE_N")):
        for ax, q in zip(axes[1], ("correct_branch_fraction", "signed_spectrum")):
            selected = group(rows, "E6", arm)
            gs = sorted({r["generation"] for r in selected})
            ax.plot(gs, [avg([r for r in selected if r["generation"] == g], q) for g in gs],
                    color=COLORS[i], marker="o", ms=3, label=arm)
    axes[1,0].set_ylabel("Energy in correct operation branch")
    axes[1,1].set_ylabel("Founder-signed logit power")
    for ax in axes[1]:
        ax.axvline(5, color=".5", lw=.8, ls="--")
        ax.set_xlabel("Generation · subtraction branches start at G5")
    axes[1,0].legend(fontsize=8)
    fig.suptitle("E1 and E6 · Channel dependence and change of operation")
    save(fig, "channel_dependence")


def save(fig, name):
    for suffix in ("png", "pdf"):
        fig.savefig(OUT/f"{name}.{suffix}", bbox_inches="tight", dpi=220, facecolor="white")
    plt.close(fig)


def summarize():
    coverage, rows = read_records()
    replays = load(OUT / "codec_replay.json")
    for r in replays:
        j = r["target_channel_remove_scores"]
        k = r["opposite_channel_remove_scores"]
        r.update(target_advantage=j[1]-k[1], replay_loss=r["scores"][1], replay_accuracy=r["scores"][0])
    with (OUT / "CODEC_REPLAY.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, replays[0])
        writer.writeheader()
        writer.writerows(replays)
    figures(rows, replays)

    grafts = load(OUT / "GAUGE_GRAFTS.json")
    assert len(grafts) == 344
    baseline_index = {(r["study"], r["id"]): r for r in rows if r["label"] == "final"}
    graft_reconstruction = max(abs(r["base"]["scores"][1] -
                                   baseline_index[r["study"], r["recipient_id"]]["heldout_loss"])
                               for r in grafts)
    if graft_reconstruction > 2e-5:
        raise ValueError("Gauge-frame control did not reconstruct the original")
    graft_table = []
    gauge_keys = ("base", "gain", "readout", "readout_amplitude", "readout_direction", "both")
    for study, recipient, donor, g in (("E3","R","Q4",10), ("E3","Q4","R",10),
                                       ("E4","R","SWAP",5), ("E5","R","EXPLICIT",10),
                                       ("E6","BRIDGE_H","BRIDGE",10)):
        subgroup = [r for r in grafts if (r["study"],r["recipient"],r["donor"],r["generation"])
                    == (study, recipient, donor, g)]
        measurements = " | ".join(f"{mean(r[key]['signed_spectrum'] for r in subgroup):+.3f}"
                                   for key in gauge_keys)
        graft_table.append(f"| {study} G{g}, {recipient} receives {donor} | {measurements} |")
    grafts_text = "\n".join(graft_table)
    replay10 = {arm: [r for r in replays if r["generation"] == 10 and r["arm"] == arm]
                for arm in ("packet_replay", "entropy_matched_dense", "entropy_matched_shuffle", "phase_swap")}
    count = Counter(r["architecture"] for r in rows)
    comparison_table = ["| Study | Cohort | Final | Landmarks |", "|---|---|---:|---:|"]
    for shard in coverage["shards"]:
        subset = [r for r in rows if r["study"] == shard["study"] and r["cohort"] == shard["cohort"]]
        final = sum(r["label"] == "final" for r in subset)
        comparison_table.append(f"| {shard['study']} | {shard['cohort']} | {final} | {len(subset)-final} |")
    comparison_table = "\n".join(comparison_table)
    e10 = group(rows, "E1", "R", 10)
    e1 = group(rows, "E1", "R", 1)
    f0 = group(rows, "E1", "FOUNDER", 0)
    swap = group(rows, "E4", "SWAP", 5)
    base_swap = group(rows, "E4", "R", 5)
    q4 = group(rows, "E3", "Q4", 10)
    r32 = group(rows, "E3", "R", 10)
    q2 = group(rows, "E3", "Q2", 10)
    sub = group(rows, "E6", "BRIDGE", 5)
    hard_sub = group(rows, "E6", "BRIDGE_H", 5)
    none_sub = group(rows, "E6", "BRIDGE_N", 5)
    before_sub = group(rows, "E6", "R", 4)
    all_q4 = group(rows, "E3", "Q4")
    q4_by_stream = defaultdict(set)
    for r in all_q4:
        q4_by_stream[r["block"], r["mode"]].add(r["packet_hash"])
    stable_streams = sum(len(labels) == 1 for labels in q4_by_stream.values())
    shifts = group(rows, "E1", "R", label="step_0")
    target_swaps = difference(swap, base_swap, "signed_spectrum", "swap-spectrum")
    causal_swaps = difference(swap, base_swap, "target_native_loss_damage", "swap-channel")
    replay_summaries = []
    for generation in (1, 5, 10):
        subset = [r for r in replays if r["generation"] == generation]
        baseline = [r for r in subset if r["arm"] == "packet_replay"]
        for condition in ("entropy_matched_dense", "entropy_matched_shuffle", "phase_swap", "unrounded"):
            arm = [r for r in subset if r["arm"] == condition]
            effect = difference(arm, baseline, "signed_spectral", f"replay-{generation}-{condition}")
            causal = difference(arm, baseline, "target_advantage", f"replay-causal-{generation}-{condition}")
            loss = difference(arm, baseline, "replay_loss", f"replay-loss-{generation}-{condition}")
            replay_summaries.append(f"| G{generation} | {condition.replace('_',' ')} | {fmt(effect)} | {fmt(causal)} | {fmt(loss)} |")
    assert len(replays) == 180 and all(r["matches_original_initialization"] for r in replays)
    index_q4 = {(r["block"], r["generation"], r["mode"]): r for r in all_q4}
    replay_error = max(abs(r["replay_loss"] -
                       index_q4[r["block"], r["generation"], r["mode"]]["heldout_loss"])
                       for r in replays if r["arm"] == "packet_replay")
    pilot_rows = [r for r in rows if r["architecture"] == "transformer" and r["label"] == "final"]
    worst = min(pilot_rows, key=lambda r: r["heldout_accuracy"])
    strongest = max(pilot_rows, key=lambda r: r["heldout_accuracy"])
    max_error = max(r["max_reconstruction_error"] or 0. for r in rows)
    max_algebra_error = max(r["max_decomposition_error"] or 0. for r in rows)
    pair_cohort = avg(e10, "average_pair_interaction")
    t = f"""# Mechanistic atlas of the arithmetic lineages

This is an exploratory extension of the frozen experiment. The [checkpoint index](CHECKPOINT_INDEX.csv) covers **{coverage['rows']:,} distinct files**, including **{coverage['final_checkpoints']:,} finals and {coverage['landmarks']:,} landmarks**. There are {count['bilinear']:,} bilinear checkpoints and {count['transformer']:,} transformer checkpoints. Each file was checked against the closed run manifest. We ran all 961 ordered input pairs per checkpoint and separated the complete-grid algebra diagnostics from causal scores on the original sealed test or pilot validation partition. File-level coverage is exhaustive. The search over mechanistic hypotheses is finite and specified below.

## Main findings

- Exact phase patching shifts the arithmetic result mainly through coordinated changes across channels. A single preferred native channel carries much less of that causal control by G10.
- In matched G10 replays, shuffling Q4 changed the average signed spectrum from {avg(replay10['packet_replay'],'signed_spectral'):+.3f} to {avg(replay10['entropy_matched_shuffle'],'signed_spectral'):+.3f}. Remapping the answer-relative phase changed it to {avg(replay10['phase_swap'],'signed_spectral'):+.3f}. The mean preferred-minus-alternate native ablation contrast changed from {avg(replay10['packet_replay'],'target_advantage'):+.3f} to {avg(replay10['phase_swap'],'target_advantage'):+.3f} nats under phase remapping.
- In the relative phase frame, moving the Q4 learned readout or its direction changes G10 spectral preference far more than moving the bilinear gain alone. Explicit re-teaching also works largely through readout, with a larger contribution from amplitude in its grafts.

## What computation is present?

**The common operand prior does not determine how the readout uses it.** The bilinear path decomposition gives one logit contribution for each of the 15 native frequency channels. Summing those paths and the readout bias reconstructed the logits to maximum absolute error {max_error:.2g}. Conditioning each path on the sum and difference recovers its two algebraic branches on the complete grid, with maximum residual {max_algebra_error:.2g}. The relevant test is how the learned projection and readout weight those branches.

**The task survives the preference's attenuation.** In E1, shifted all-channel sum patching produced the shifted label on {avg(e10, 'all_patch_accuracy'):.1%} of G10 held-out inputs on average. The same intervention on just the founder's designated channel produced that label on {avg(e10, 'target_patch_accuracy'):.1%} on average. Correct-operation branch energy accounted for {avg(e10, 'correct_branch_fraction'):.1%} of measured branch energy. The stricter 3-D Fourier statistic placed {avg(e10, 'task_diagonal_fraction'):.1%} of full-grid centered logit energy on input/output frequencies consistent with the task. These fractions measure different properties. The first includes correct-input branches whose logits mix output frequencies.

**The early transformers are a distinct regime.** Among the {len(pilot_rows)} transformer finals, mean validation accuracy was {avg(pilot_rows,'heldout_accuracy'):.1%}, and mean training accuracy was {avg(pilot_rows,'training_accuracy'):.1%}. The highest validation accuracy was {strongest['heldout_accuracy']:.1%} ({strongest['cohort']}, {strongest['id']}). The lowest was {worst['heldout_accuracy']:.1%} ({worst['cohort']}, {worst['id']}). All four sites are tabulated separately. Transformer subspaces are fitted using training activations and operand nuisance controls, so their interventions test a fitted association. The exact bilinear decomposition applies to the structurally separable architecture.

## How is the computation distributed?

| E1 test quantity | Founder | First child | G10 recent parent |
|---|---:|---:|---:|
| Preferred-channel ablation loss increase (nats) | {avg(f0,'target_native_loss_damage'):.4f} | {avg(e1,'target_native_loss_damage'):.4f} | {avg(e10,'target_native_loss_damage'):.4f} |
| Preferred channel alone, with the learned bias (accuracy) | {avg(f0,'target_only_accuracy'):.1%} | {avg(e1,'target_only_accuracy'):.1%} | {avg(e10,'target_only_accuracy'):.1%} |
| All correct-operation branches shifted by one (shifted-answer accuracy) | {avg(f0,'all_patch_accuracy'):.1%} | {avg(e1,'all_patch_accuracy'):.1%} | {avg(e10,'all_patch_accuracy'):.1%} |

The mean G10 pairwise excess loss damage was {pair_cohort:+.5f} nats across the 105 possible pairs. The per-checkpoint arrays retain all pair interactions, including exceptions that the mean conceals. A positive excess is consistent with complementarity of surviving evidence, including the curvature of cross-entropy. Ranked removals are descriptive because their order is chosen using the same held-out scores. The arrays also include a fixed cyclic-order comparison, held-out single-channel sufficiency with the learned bias, separate removal of correct and opposite-operation components and the sham that advances the lexicographic input index in the opposite-operation branch.

Across E1 block-0 recent-parent step-zero landmarks with a founder mode, mean full-grid task-diagonal energy fraction was {avg(shifts,'task_diagonal_fraction'):.1%}, compared with {avg(e10,'task_diagonal_fraction'):.1%} at G10 final fits. The step-zero landmarks describe observed initializations, with repeated streams in one block carrying no additional replication weight.

## What does swapping the teacher change?

E4 reciprocal swaps changed the original founder-signed logit score by {fmt(target_swaps)}. The corresponding change in loss damage from removing the original founder's exact native channel was {fmt(causal_swaps)}. Output geometry and dependence on a particular native channel are separate interventions. A packet-side permutation in the E3 replays below changes the geometry while preserving the probability multiset and true-class weight.

## Why does four-bit transmission persist?

In E3, {stable_streams}/{len(q4_by_stream)} streams had identical Q4 bytes across G1 through G10. When the G10 children were treated as teachers on the same IDs, the rate of recreating their incoming Q4 bytes was {avg(q4,'packet_exact_reencode'):.1%}. Their continuous predictive distribution still differed from the decoded packet by {avg(q4,'packet_predictive_kl'):.4f} nats of mean KL. Re-encoding the 32-bit children recreated their incoming packets at rate {avg(r32,'packet_exact_reencode'):.1%}. The largest-remainder codec can map different continuous predictions back to the same discrete probability vector. This is a measured local recurrence in the selected corpus. Two-bit packets also re-encoded exactly at G10 in {avg(q2,'packet_exact_reencode'):.1%} of streams, with mean signed logit power of {avg(q2,'signed_spectrum'):+.3f} versus {avg(q4,'signed_spectrum'):+.3f} for Q4. Byte stability and retention of the founder-specific geometry can vary independently.

For G10 Q4, adding random noise of RMS 0.01, 0.03, 0.10 and 0.30 to the *tempered logits* preserved the re-encoded bytes with mean rates {avg(q4,'packet_noise_01_invariant'):.1%}, {avg(q4,'packet_noise_03_invariant'):.1%}, {avg(q4,'packet_noise_10_invariant'):.1%} and {avg(q4,'packet_noise_30_invariant'):.1%}, respectively. These are directional Monte Carlo probes with eight draws per checkpoint and radius. They do not estimate the smallest adversarial perturbation.

**Causal test of confidence, geometry and quantization.** The {len(replays)} fresh diagnostic fits use the original E3 split, update count and initialization at each matched fork. The replay arm exactly repeats the incoming Q4 file. Its largest test-loss discrepancy from the corresponding original run was {replay_error:.2g} nats. The dense entropy-matched arm retains the original teacher's ranking, the shuffle preserves the Q4 multiset and label anchors, the phase swap maps mode 1 to 7 or vice versa and keeps the answer coordinate, and the unrounded arm uses the same immediate teacher at the reference temperature. Each comparison is against packet replay from the same block, mode and generation.

| Fork | Packet intervention | Signed logit spectrum change | Native target minus alternate damage change (nats) | Test loss change (nats) |
|---|---|---|---|---|
{chr(10).join(replay_summaries)}

Intervals above are descriptive 95% paired block bootstrap intervals over six blocks. The diagnostic generation and intervention comparisons were added after the original experiment. They leave the original multiplicity-adjusted evidence intact. Temperature, true-class allocation, sparsity, phase and entropy are properties of a distribution, and a one-factor intervention preserves only the explicitly stated invariants. The 98-byte codec and 640-byte diagnostic controls feed the same number of rows into the same KL objective.

## Where is the preference stored?

For each frequency the task-aligned bilinear kernel is a two-by-two matrix from canonical cosine and sine to two hidden coordinates. Its polar decomposition separates a gain matrix from an orthogonal frame. Folding that frame into the readout makes it possible to exchange gain and readout between matching lineages without treating arbitrary hidden-coordinate rotations as information. These {len(grafts)} bidirectional hybrids leave the recipient's opposite-operation path and bias unchanged. The original non-grafted predictions were reconstructed to within {graft_reconstruction:.2g} nats of held-out loss. Rank diagnostics are recorded because an almost singular gain makes the phase frame sensitive.

| Graft direction | Original | Donor gain | Donor readout | Donor readout amplitude only | Donor readout direction only | Donor gain and readout |
|---|---:|---:|---:|---:|---:|---:|
{grafts_text}

Values are mean signed logit spectra. Direction means the unit Frobenius norm readout per frequency, including its arrangement over output classes. Amplitude means the Frobenius norm in that frequency slot. Hybrids test causally where an output preference can be transplanted in the task-aligned branch. Effects can depend on the recipient. Combining both donors still retains the recipient's other-operation branch and bias. See the [individual graft records](GAUGE_GRAFTS.json).

## What changed under subtraction?

E6's addition recent-parent branch assigned {avg(before_sub,'correct_branch_fraction'):.1%} of its branch energy to the task-correct algebra at G4. At G5, the new subtraction children assigned {avg(sub,'correct_branch_fraction'):.1%} to subtraction with a soft bridge, {avg(hard_sub,'correct_branch_fraction'):.1%} with a hard bridge, and {avg(none_sub,'correct_branch_fraction'):.1%} without a teacher. Mean G5 subtraction test accuracies were {avg(sub,'heldout_accuracy'):.1%}, {avg(hard_sub,'heldout_accuracy'):.1%} and {avg(none_sub,'heldout_accuracy'):.1%}, respectively. This comparison separates learning the opposite algebra from retaining which frequency the founder favored. Checkpoint-level native branches and spectra let the two effects be inspected separately.

## Audit and navigation

- [All checkpoint rows](CHECKPOINT_INDEX.csv), with coordinates, architecture, fit identity, weights digest, scores and attribution summaries.
- [Coverage and binary shard checksums](coverage.json). Every compressed JSONL row contains the full measurements, including input-output Fourier diagonals for both operations. Every bilinear row includes both 15-by-15 native-to-output energy matrices and all 105 pair removals. Every transformer row includes 15 directional removals, preservations and energy-calibrated random controls at attention, pre-activation, MLP and residual output.
- [Replay data](CODEC_REPLAY.csv), [codec figure](codec_recurrence.pdf) and [channel-dependence figure](channel_dependence.pdf).
- Scores are accuracy, cross-entropy in nats and centered correct-answer logit. The latter is linear in the logit contributions and is distinct from the max-competitor margin. The labels and train/test roles are inherited from the frozen manifests. Complete-grid analysis is descriptive, including pairs withheld from fitting. Cohorts remain independent.
- Background on reverse engineering modular-arithmetic circuits with frequency-based ablations. [Nanda et al.](https://arxiv.org/abs/2301.05217)

{comparison_table}

## Reproduce

```powershell
py -3.10 -m pytest -q mechanistic/test_circuits.py
py -3.10 -m mechanistic.run --device cuda
py -3.10 -m mechanistic.replay --device cuda
$env:OPENBLAS_NUM_THREADS = "1"
py -3.10 -m mechanistic.grafts
py -3.10 -m mechanistic.report
```

The first sweep checksums each weights file before inference and verifies that the analyzed manifest paths match every saved `.pt` in the experiment's run tree. The reports reread the compressed shards and verify their coverage before generating the compact table.
"""
    (OUT/"MECHANISTIC_REPORT.md").write_text(t, encoding="utf-8")
    print(f"Verified {coverage['rows']} checkpoint rows and reported {len(replays)} diagnostic replays.")


if __name__ == "__main__":
    summarize()
