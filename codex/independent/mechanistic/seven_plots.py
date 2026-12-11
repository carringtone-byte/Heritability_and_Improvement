"""Render the seven mechanistic research figures and their plotted values."""
import csv
import gzip
import json
from pathlib import Path

from matplotlib.colors import PowerNorm
from matplotlib.ticker import PercentFormatter
import numpy as np

from mechanistic.plot_style import (
    BLUE, GREEN, GREY, MUTED, ORANGE, OUT, PURPLE,
    blocks, figure, file, panel, series,
)
from src.data import digest, load

ROOT = Path("outputs/mechanistic")
EXPORT = []


def plot_values(fig, panel_name, condition, x, values):
    EXPORT.extend((fig, panel_name, condition, x, block, val) for block, val in values.items())
    return values


def checked_source(name):
    manifest = load(ROOT / "coverage.json")
    entry = next(v for v in manifest["shards"] if Path(v["path"]).name == name)
    path = Path(entry["path"])
    if digest(path) != entry["sha256"]:
        raise ValueError(f"Checkpoint analysis failed its checksum: {path}")
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def final_rows(rows, study, arm=None, generation=None):
    return [r for r in rows if r["study"] == study and r["cohort"] == "confirmation"
            and r["mode"] in ("1", "7") and r["label"] == "final"
            and (arm is None or r["arm"] == arm)
            and (generation is None or int(r["generation"]) == generation)]


def inheritance(rows):
    identifier = "01_inheritance_and_arithmetic"
    e1 = final_rows(rows, "E1")
    fig, axes = figure(2, 2, (10.6, 7.7), "Arithmetic persists as founder-channel reliance fades",
                       "E1 · 8 independent blocks, averaging both modes within block. Lines are means and bands are 95% block bootstrap intervals.")
    metrics = (
        ("signed_spectrum", "Founder-aligned output geometry", "Founder-signed power contrast"),
        ("target_native_loss_damage", "Remove the founder’s native channel", "Increase in test cross-entropy (nats)"),
        ("target_only_accuracy", "Keep only the founder’s native channel", "Held-out accuracy"),
    )
    for ax, (key, heading, ylabel), letter in zip(axes.flat, metrics, "ABC"):
        for arm, label, color, style, mark in (
                ("H", "Hard targets", GREY, "--", "s"), ("S", "Shuffled targets", ORANGE, ":", "^"),
                ("R", "Recent-parent soft targets", BLUE, "-", "o")):
            generations = list(range(11))
            curve = [blocks([r for r in e1 if int(r["generation"]) == g and
                             r["arm"] == ("FOUNDER" if g == 0 else arm)], key) for g in generations]
            series(ax, generations, [plot_values(identifier, letter, label, g, b) for g,b in zip(generations,curve)],
                   label, color, style, mark, traces=arm=="R" and letter=="A")
        panel(ax, letter, heading)
        ax.set_ylabel(ylabel)
        if letter == "C":
            ax.yaxis.set_major_formatter(PercentFormatter(1.))
        if letter == "A":
            ax.axhline(0, color=GREY, lw=.8)
            ax.legend(loc="upper right", fontsize=8)
    ax = axes[1,1]
    panel(ax, "D", "Shift the desired answer by +1")
    for key, label, color, style, mark in (
        ("all_patch_accuracy", "Shift all task-correct channels", GREEN, "-", "o"),
        ("target_patch_accuracy", "Shift the founder channel only", PURPLE, "--", "s"),
    ):
        curve = [blocks([r for r in e1 if int(r["generation"])==g and
                         r["arm"] == ("FOUNDER" if g == 0 else "R")], key) for g in range(11)]
        series(ax, list(range(11)), [plot_values(identifier, "D", label, g, b) for g,b in enumerate(curve)],
               label,color,style,mark)
    ax.set_ylabel("Accuracy on shifted answer")
    ax.set_ylim(-.06, 1.07)
    ax.yaxis.set_major_formatter(PercentFormatter(1.))
    ax.legend(loc="center right", fontsize=8)
    for ax in axes.flat:
        ax.set_xlabel("Generation")
        ax.set_xticks(range(0, 11, 2))
    file(fig, identifier)


def routing():
    identifier = "02_frequency_routing_atlas"
    e1 = checked_source("E1_confirmation.jsonl.gz")
    e3 = checked_source("E3_confirmation.jsonl.gz")
    spec = ((e1, "FOUNDER", 0, "E1 founders", "8 blocks"),
            (e1, "R", 10, "E1 float32 G10", "8 blocks"),
            (e3, "Q4", 10, "E3 four-bit G10", "6 blocks"))
    fig, axes = figure(2, 3, (11.4, 8.2), "Which native channels route power to which output frequencies?",
                       "Each checkpoint’s task-correct energy matrix sums to 100% before averaging. The shared color scale uses a square-root transform.")
    vmax = 1.
    image = None
    for col, (source, arm, g, heading, size) in enumerate(spec):
        for row, mode in enumerate((1, 7)):
            selected = [r for r in source if r["arm"] == arm and r["generation"] == g
                        and r["mode"] == mode and r["label"] == "final"]
            arrays = {}
            for r in selected:
                a = np.asarray(r["circuit"]["output_transfer"], dtype=float)
                arrays[r["block"]] = a / a.sum()
            aggregate = np.mean(list(arrays.values()), axis=0)
            ax = axes[row,col]
            image = ax.imshow(aggregate, origin="lower", cmap="cividis",
                              norm=PowerNorm(.5, vmin=0., vmax=vmax), interpolation="nearest")
            ax.grid(False)
            ax.set_xticks([0,3,6,10,14], [1,4,7,11,15])
            ax.set_yticks([0,3,6,10,14], [1,4,7,11,15])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if col == 0:
                ax.set_ylabel(f"Founder mode {mode}\nNative channel")
            if row == 1:
                ax.set_xlabel("Output frequency")
            if row == 0:
                ax.set_title(f"{heading} · {size}")
            ax.scatter([mode-1], [mode-1], s=70, marker="s", facecolor="none",
                       edgecolor="#C24430" if aggregate[mode-1,mode-1]>.35 else "white", lw=1.)
            for a in range(15):
                for b in range(15):
                    plot_values(identifier, f"mode-{mode}", heading, f"{a+1}:{b+1}",
                                {k: matrix[a,b] for k,matrix in arrays.items()})
    colorbar = fig.colorbar(image, ax=axes.ravel().tolist(), shrink=.74, location="right")
    colorbar.set_label("Fraction of total task-correct routing energy")
    colorbar.set_ticks([0,.01,.05,.15,.35,.65,1])
    colorbar.ax.yaxis.set_major_formatter(PercentFormatter(1.))
    del e1, e3
    file(fig, identifier)


def recurrence(rows):
    identifier = "03_precision_and_packet_recurrence"
    fig, axes = figure(2, 2, (10.6, 7.8), "Byte-stable packets can preserve very different spectral signals",
                       "E3 · 6 independent blocks. Lines and dots are block means. Bands and bars show 95% block bootstrap intervals.")
    schemes = (("R", "Float32", BLUE, "--", "o"), ("Q8", "8-bit", PURPLE, ":", "^"),
               ("Q2", "2-bit", ORANGE, "--", "s"), ("Q4", "4-bit", GREEN, "-", "D"))
    generations = list(range(1, 11))
    for ax, label, key, heading, ylabel in zip(
            (axes[0,0],axes[0,1],axes[1,0]), "ABC",
            ("signed_spectrum", "packet_exact_reencode", "packet_predictive_kl"),
            ("Founder-specific signal", "Does the child recreate the same bytes?", "Continuous prediction versus received packet"),
            ("Founder-signed power contrast", "Exact next handoff", "KL divergence (nats)")):
        for arm, name, color, style, mark in schemes:
            pred = final_rows(rows,"E3",arm)
            if key == "packet_exact_reencode":
                pred = [{**r, key: int(r[key] == "True")} for r in pred]
            curve = [blocks([r for r in pred if int(r["generation"])==g], key) for g in generations]
            series(ax, generations, [plot_values(identifier, label, name, g, b) for g,b in zip(generations,curve)],
                   name, color, style, mark)
        panel(ax,label,heading)
        ax.set(ylabel=ylabel,xlabel="Generation")
        ax.set_xticks([1,2,4,6,8,10])
    axes[0,0].legend(fontsize=8, ncol=2, loc="center right")
    exact = axes[0,1]
    exact.set_ylim(-.09,1.09)
    exact.yaxis.set_major_formatter(PercentFormatter(1.))
    exact.text(2,.88,"2-bit and 4-bit",color=MUTED)
    exact.text(2,.11,"Float32 and 8-bit",color=MUTED)
    ax=axes[1,1]
    panel(ax,"D","How sensitive is the G10 codec?")
    for arm, name, color, style, mark in schemes:
        if arm=="R":
            continue
        pred = final_rows(rows,"E3",arm,10)
        keys = ("packet_noise_01_invariant","packet_noise_03_invariant",
                "packet_noise_10_invariant","packet_noise_30_invariant")
        x = [.01,.03,.1,.3]
        series(ax,x,[plot_values(identifier,"D",name,k,blocks(pred,key)) for k,key in zip(x,keys)],
               name,color,style,mark)
    ax.set_xscale("log")
    ax.set_xticks([.01,.03,.1,.3],["0.01","0.03","0.10","0.30"])
    ax.set(xlabel="Noise RMS in tempered logits", ylabel="Bytes unchanged from unperturbed re-encode")
    ax.yaxis.set_major_formatter(PercentFormatter(1.))
    ax.legend(fontsize=8)
    file(fig, identifier)


def main():
    from mechanistic.plot_interventions import grafts, replay, swaps, transfer

    with (ROOT/"CHECKPOINT_INDEX.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    coverage = load(ROOT/"coverage.json")
    if len(rows) != coverage["rows"]:
        raise ValueError("Checkpoint index and atlas coverage disagree")
    replays = load(ROOT/"codec_replay.json")
    for row in replays:
        row["target_advantage"] = row["target_channel_remove_scores"][1] - row["opposite_channel_remove_scores"][1]
        row["replay_loss"] = row["scores"][1]
    inheritance(rows)
    routing()
    recurrence(rows)
    replay(replays, plot_values)
    grafts(load(ROOT/"GAUGE_GRAFTS.json"), plot_values)
    swaps(rows, final_rows, plot_values)
    transfer(rows, final_rows, plot_values)
    with (OUT/"PLOT_VALUES.csv").open("w", newline="", encoding="utf-8") as handle:
        writer=csv.writer(handle)
        writer.writerow(("figure","panel","condition","position_or_generation","block","value"))
        writer.writerows(EXPORT)
    print(f"Wrote seven paired PNG/PDF figures and {len(EXPORT):,} plotted values to {OUT}")


if __name__ == "__main__":
    main()
