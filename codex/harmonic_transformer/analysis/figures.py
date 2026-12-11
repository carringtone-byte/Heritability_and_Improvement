"""Five vector and raster figures. Fallbacks display completed pilot controls."""
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis.stats import paired
from analysis.tables import mode_scores

PALETTE = ["#0072B2", "#D55E00", "#009E73", "#6B488F", "#946000", "#485466"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold",
                     "axes.grid": True, "grid.alpha": .19})


def save(fig, name):
    directory = Path("outputs/figures")
    directory.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        fig.savefig(directory / f"{name}.{extension}", dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def curve(ax, rows, key, group, x, label, color):
    blocks = defaultdict(list)
    for row in rows:
        if row.get(key) is not None:
            blocks[row[group]].append((row[x], row[key]))
    points = defaultdict(list)
    for _, values in sorted(blocks.items()):
        values = sorted(values)
        for at, value in values:
            points[at].append(value)
        ax.plot(*zip(*values), color=color, alpha=.20, linewidth=1)
    if points:
        xs = sorted(points)
        summary = [paired(points[at], f"figure-{label}-{at}") for at in xs]
        ax.plot(xs, [r["mean"] for r in summary], "o-", ms=3, color=color,
                label=f"{label} (max n={max(r['n'] for r in summary)})")
        if all(r["interval"] is not None for r in summary):
            ax.fill_between(xs, [r["interval"][0] for r in summary], [r["interval"][1] for r in summary],
                            color=color, alpha=.12)


def trajectory(study, cohort, raw, rows):
    pilot = cohort.startswith("pilot")
    fig, axes = plt.subplots(2 if pilot else 3, 2, figsize=(10, 6.5 if pilot else 9),
                             constrained_layout=True, sharey="row")
    for col, mode in enumerate((1, 7)):
        axes[0, col].set_title(f"Founder mode {mode}")
        if pilot:
            for index, arm in enumerate(sorted({r["arm"] for r in rows if r["generation"] == 0})):
                selected = [r for r in raw if r["run"]["arm"] == arm and r["mode"] == mode]
                field = [{"block": r["run"]["block"], **point} for r in selected for point in r["run"]["curve"]]
                for ax, key in zip(axes[:, col], ("train_acc", "val_acc")):
                    curve(ax, field, key, "block", "step", arm, PALETTE[index])
            grids = sorted({r["arm"] for r in rows if r["generation"] == 0})
            for index, arm in enumerate(grids):
                selected = [r for r in raw if r["run"]["arm"] == arm and r["mode"] is None]
                field = [{"block": r["run"]["block"], **point} for r in selected for point in r["run"]["curve"]]
                for ax, key in zip(axes[:, col], ("train_acc", "val_acc")):
                    curve(ax, field, key, "block", "step", f"{arm} unconditioned", [".40", ".57", ".73"][index])
            axes[1, col].set_xlabel("Optimizer updates")
        else:
            baseline = {(r["block"], r["generation"]): r for r in rows if r["arm"] == "N"}
            for index, arm in enumerate(("R", "H", "S", "N")):
                selected = []
                for row in rows:
                    if row["arm"] == "FOUNDER" and row["mode"] == (None if arm == "N" else mode):
                        pass
                    elif row["arm"] != arm or row["mode"] != (None if arm == "N" else mode):
                        continue
                    entry = {**row, "spectral": row[f"spectral_mode{mode}"], "corrected": None}
                    n = baseline.get((row["block"], row["generation"]))
                    if n is not None and entry["spectral"] is not None and n[f"spectral_mode{mode}"] is not None:
                        entry["corrected"] = entry["spectral"] - n[f"spectral_mode{mode}"]
                    selected.append(entry)
                for ax, key in zip(axes[:, col], ("accuracy", "spectral", "corrected")):
                    curve(ax, selected, key, "block", "generation", arm, PALETTE[index])
            axes[-1, col].set_xlabel("Generation")
    for ax, label in zip(axes[:, 0], ("Train accuracy", "Validation accuracy") if pilot else
                         ("Test accuracy", "Founder-signed spectral score", "Score minus no-teacher control")):
        ax.set_ylabel(label)
    axes[0, 1].legend(fontsize=8, loc="best")
    fig.suptitle(f"{study} / {cohort} | {'Optimization pilot' if pilot else 'Lineage dynamics'}")
    save(fig, "01_lineage_dynamics")


def atlas(study, cohort, raw):
    generation = max(r["run"]["generation"] for r in raw)
    if cohort.startswith("pilot"):
        selected = [r for r in raw if r["run"]["generation"] == 0 and r["mode"] in (1, 7)]
        title = "Development founders, all profiles"
    else:
        selected = [r for r in raw if r["run"]["generation"] == generation and r["run"]["arm"] == "R"]
        title = f"Recent parent, G{generation}"
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), constrained_layout=True)
    sites = ("attention", "mlp", "final")
    limit = max(1., max(abs(np.mean([
        item["metrics"]["sites"][site]["modes"][str(k)]["remove"]["damage"]["loss"]
        for item in selected if item["mode"] == mode]))
        for site in sites for k in range(1, 16) for mode in (1, 7)))
    for col, mode in enumerate((1, 7)):
        subset = [r["metrics"] for r in selected if r["mode"] == mode]
        if not subset:
            continue
        power = [np.mean([r[key] for r in subset], axis=0) for key in ("embedding", "unembedding")]
        power.append(np.mean([r["output"]["power"] for r in subset], axis=0))
        normalized = np.asarray(power) / np.maximum(np.asarray(power).sum(1, keepdims=True), 1e-12)
        image = axes[0, col].imshow(normalized, cmap="cividis", aspect="auto", vmin=0, vmax=1)
        axes[0, col].set_title(f"Mode {mode}, n={len(set(r['run']['block'] for r in selected))} blocks")
        axes[0, col].set_yticks(range(3), ["Embedding", "Unembedding", "Logits"])
        changes = np.array([[np.mean([r["sites"][site]["modes"][str(k)]["remove"]["damage"]["loss"]
                                      for r in subset]) for k in range(1, 16)] for site in sites])
        heat = axes[1, col].imshow(changes, cmap="RdBu_r", aspect="auto", vmin=-limit, vmax=limit)
        axes[1, col].set_yticks(range(3), ["Attention", "MLP", "Final"])
        for ax in axes[:, col]:
            ax.set_xticks([0, 3, 6, 10, 14], [1, 4, 7, 11, 15])
        axes[1, col].set_xlabel("Real Fourier frequency pair")
    fig.colorbar(image, ax=list(axes[0]), label="Power fraction")
    fig.colorbar(heat, ax=list(axes[1]), label="Loss change (nats)")
    fig.suptitle(f"{study} / {cohort} | Circuit atlas\n{title}")
    save(fig, "02_circuit_atlas")


def contrast(study, cohort, rows):
    generation = 5 if study == "E4" else max(r["generation"] for r in rows)
    selected = [r for r in rows if r["generation"] == generation and r["mode"] in (1, 7)]
    arms = sorted({r["arm"] for r in selected})
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
    for ax, key, label in zip(axes, ("spectral", "causal_random"),
                              ("Founder-signed output score", "Target − random loss damage (nats)")):
        for j, arm in enumerate(arms):
            for mode, dx, mark in [(1, -.12, "o"), (7, .12, "s")]:
                subset = [r for r in selected if r["arm"] == arm and r["mode"] == mode and r[key] is not None]
                vals = [row[key] for row in subset]
                ax.scatter([j + dx] * len(vals), vals, color=PALETTE[(mode == 7)], marker=mark,
                           label=f"Mode {mode}" if j == 0 else None, alpha=.8)
        ax.axhline(0, color=".5", lw=.8)
        ax.set_xticks(range(len(arms)), arms)
        ax.set_ylabel(label)
    axes[1].legend()
    suffix = "reciprocal swaps and controls" if "SWAP" in arms else "completed controls · swaps unexecuted"
    fig.suptitle(f"{study} / {cohort} / G{generation} | {suffix}")
    save(fig, "03_transmission_controls")


def tradeoff(study, cohort, raw, rows):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    if study == "E2":
        indexed = {(r["block"], r["generation"], r["arm"], r["mode"]): r for r in rows}
        paired_rows = []
        for row in rows:
            if row["arm"] != "A":
                continue
            other = indexed.get((row["block"], row["generation"], "R", row["mode"]))
            if other is None or row["spectral"] is None or other["spectral"] is None:
                continue
            paired_rows.append({**row, "delta": row["accuracy"] - other["accuracy"],
                                "delta_s": row["spectral"] - other["spectral"]})
        for i, mode in enumerate((1, 7)):
            subset = [r for r in paired_rows if r["mode"] == mode]
            curve(axes[0], subset, "delta", "block", "generation", f"A − R mode {mode}", PALETTE[i])
            for row in subset:
                axes[1].scatter(row["delta"], row["delta_s"], color=PALETTE[i], alpha=.55)
        axes[0].set(xlabel="Generation", ylabel="Paired accuracy change")
        axes[1].set(xlabel="Paired accuracy change", ylabel="Paired spectral change")
        axes[0].legend(fontsize=8)
    else:
        selected = [r for r in rows if r["mode"] in (1, 7)]
        for i, (mode, marker) in enumerate(((1, "o"), (7, "s"))):
            subset = [r for r in selected if r["mode"] == mode and r["spectral"] is not None]
            axes[0].scatter([r["accuracy"] for r in subset], [r["spectral"] for r in subset],
                            color=PALETTE[i], marker=marker, label=f"Mode {mode}", alpha=.75)
            axes[1].scatter([r["spectral"] for r in subset], [r["causal_random"] for r in subset],
                            color=PALETTE[i], marker=marker, alpha=.75)
        axes[0].set(xlabel="Holdout accuracy", ylabel="Founder-signed output score")
        axes[1].set(xlabel="Founder-signed output score", ylabel="Target − random damage (nats)")
        axes[0].legend()
    title = "Adaptation contrasts" if study == "E2" else "Observed competence and mechanism · adaptation unexecuted"
    fig.suptitle(f"{study} / {cohort} | {title}")
    save(fig, "04_competence_and_mechanism")


def information(study, cohort, rows, stabilization=None):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    selected = [r for r in rows if r["arm"] == "N" or r["mode"] in (1, 7)]
    g = max(r["generation"] for r in selected)
    selected = [r for r in selected if r["generation"] == g]
    for i, arm in enumerate(sorted({r["arm"] for r in selected})):
        group = [r for r in selected if r["arm"] == arm]
        axes[0].scatter([r["packet_bytes"] for r in group], [r["accuracy"] for r in group],
                        color=PALETTE[i % len(PALETTE)], label=arm, alpha=.65)
        finite = [r for r in group if r["packet_contrast"] is not None and r["spectral"] is not None]
        if stabilization is None:
            axes[1].scatter([r["packet_contrast"] * (1 if r["mode"] == 1 else -1) for r in finite],
                            [r["spectral"] for r in finite], color=PALETTE[i % len(PALETTE)], alpha=.65)
    axes[0].set(xlabel="Serialized bytes (including IDs and header)", ylabel="Holdout accuracy")
    axes[0].legend(fontsize=8, ncol=2)
    if stabilization is None:
        axes[1].set(xlabel="Founder-signed packet probability score", ylabel="Founder-signed child logit score")
        axes[1].set_title("Completed transmission controls")
    else:
        for i, arm in enumerate(("R", "CAL", "T4", "EXPLICIT")):
            group = [r for r in stabilization if r["arm"] == arm and r["generation"] == 10 and r["spectral"] is not None]
            axes[1].scatter([r["accuracy"] for r in group], [r["spectral"] for r in group],
                            color=PALETTE[i], label=arm, alpha=.65)
        axes[1].set(xlabel="Test accuracy", ylabel="Founder-signed output score")
        axes[1].set_title("E5 / confirmation / G10")
        axes[1].legend(fontsize=8)
    axes[0].set_title(f"{study} / {cohort} / G{g}")
    suffix = "Information and stabilization" if study == "E3" else "Packet controls · capacity sweep unexecuted"
    fig.suptitle(suffix)
    save(fig, "05_information_and_stabilization")

