"""Audit every Transformer checkpoint row and report architecture-specific interventions."""
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis.stats import paired
from mechanistic.run import OUT, inventories
from src.data import digest, load

CORE = ("study","cohort","id","mode","block","arm","parent","teacher","generation","step","label",
        "task","architecture","checkpoint","sha256","packet_hash")


def scalar(row):
    values = {k: row[k] for k in CORE}
    values["test_accuracy"], values["test_loss"], _ = row["scores_heldout"]
    c = row["circuit"]
    a = c["attention_controls"]
    vals = row["holdout_spectrum"]["fraction"]
    mode = row["mode"]
    values["signed_spectrum"] = None if mode not in (1,7) or vals is None else (vals[0]-vals[6])*(1 if mode==1 else -1)
    for action in ("uniform","position_only","no_attention","no_ffn_output"):
        values[f"{action}_accuracy"], values[f"{action}_loss"], _ = a[action]
    values["mean_attention_std"] = float(np.mean(a["head_left_attention_std"]))
    values["forward_error"] = a["attention_reconstruction_max"]
    values["readout_error"] = c["reconstruction_max"]
    correct = sum(c["correct_branch_energy"])
    other = sum(c["other_branch_energy"])
    joint = sum(c["interaction_energy"])
    total = max(correct+other+joint,1e-20)
    values["task_branch_fraction"] = correct/total
    values["operation_interaction_fraction"] = joint/total
    values["task_grid_diagonal"] = row["grid_fft"]["correct_fraction"]
    values["all_channel_shift_accuracy"] = c["patch_sum_plus_one_all"][0]
    values["mean_pair_interaction_nats"] = float(np.mean(c["heldout"]["pair_loss_interaction"]))
    values["target_native_damage"] = None if mode not in (1,7) else c["heldout"]["remove_one"][mode-1][1]-values["test_loss"]
    values["alternate_native_damage"] = None if mode not in (1,7) else c["heldout"]["remove_one"][7-mode][1]-values["test_loss"]
    values["target_only_accuracy"] = None if mode not in (1,7) else c["heldout"]["only_one"][mode-1][0]
    p = row["packet"]
    values["packet_reencodes"] = None if p is None else p["incoming_reencoded_equal"]
    values["packet_predictive_kl"] = None if p is None else p["decoded_kl"]
    return values


def collect():
    coverage = load(OUT/"coverage.json")
    expected = {p: item[2] for _,registry,_ in inventories() for p,item in registry.items()}
    seen={}
    output=[]
    for shard in coverage["shards"]:
        if digest(shard["path"]) != shard["sha256"]:
            raise ValueError("Changed atlas shard")
        with gzip.open(shard["path"], "rt", encoding="utf-8") as handle:
            for line in handle:
                item=json.loads(line)
                path=Path(item["checkpoint"])
                if path in seen or item["architecture"]!="harmonic_transformer":
                    raise ValueError("Duplicate checkpoint or non-Transformer in the atlas")
                seen[path]=item["sha256"]
                output.append(scalar(item))
    if expected != seen or len(output)!=coverage["rows"]:
        raise ValueError("Atlas coverage does not match every checkpoint path and digest")
    with (OUT/"CHECKPOINT_INDEX.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,output[0])
        writer.writeheader()
        writer.writerows(output)
    return coverage,output


def group(rows,study,arm,generation=None,stage="final"):
    return [r for r in rows if r["study"]==study and r["arm"]==arm and r["cohort"]=="confirmation"
            and r["label"]==stage and r["mode"] in (1,7)
            and (generation is None or r["generation"]==generation)]


def mean(rows,key):
    return float(np.mean([r[key] for r in rows if r[key] is not None]))


def bands(rows,key,id):
    blocks=defaultdict(list)
    for r in rows:
        blocks[r["block"]].append(r[key])
    b=[float(np.mean(v)) for v in blocks.values()]
    return paired(b,id)


def plot_atlas(rows):
    plt.rcParams.update({"axes.grid":True,"grid.alpha":.21,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    fig, axes = plt.subplots(2,2,figsize=(9.5,7),constrained_layout=True)
    styles=(("test_accuracy","Learned attention","#1B5E87"),("position_only_accuracy","Position-only weights","#B65235"),
            ("uniform_accuracy","Uniform weights","#08836C"),("no_ffn_output_accuracy","Remove FFN output","#6C4B8C"),
            ("no_attention_accuracy","Remove attention","#5D666D"))
    e1 = [group(rows,"E1","FOUNDER",0)] + [group(rows,"E1","R",g) for g in range(1,11)]
    g=list(range(11))
    for key,label,color in styles:
        stats=[bands(c,key,f"{key}/{i}") for i,c in enumerate(e1)]
        axes[0,0].plot(g,[r["mean"] for r in stats],"o-",ms=3,label=label,color=color)
        axes[0,0].fill_between(g,[r["interval"][0] for r in stats],[r["interval"][1] for r in stats],color=color,alpha=.14)
    axes[0,0].set_title("E1 / attention and feed-forward interventions")
    axes[0,0].set(ylabel="Held-out accuracy",xlabel="Generation")
    axes[0,0].legend(fontsize=7)
    specs=(("target_native_damage","Preferred frequency","#1B5E87"),("alternate_native_damage","Alternate frequency","#B65235"))
    for key,label,color in specs:
        stats=[bands(c,key,f"{key}/{i}") for i,c in enumerate(e1)]
        axes[0,1].plot(g,[r["mean"] for r in stats],"o-",ms=3,label=label,color=color)
        axes[0,1].fill_between(g,[r["interval"][0] for r in stats],[r["interval"][1] for r in stats],color=color,alpha=.14)
    axes[0,1].set(title="E1 / exact native path removal",xlabel="Generation",ylabel="Loss increase (nats)")
    axes[0,1].legend(fontsize=7)
    for arm,color in (("R","#1B5E87"),("Q2","#B65235"),("Q4","#08836C"),("Q8","#6C4B8C")):
        s=[group(rows,"E3",arm,i) for i in range(1,11)]
        for ax,key in zip(axes[1],("signed_spectrum","packet_reencodes")):
            b=[bands(v,key,f"{arm}/{key}/{i}") for i,v in enumerate(s)]
            ax.plot(range(1,11),[z["mean"] for z in b],"o-",ms=3,color=color,label=arm)
            ax.fill_between(range(1,11),[z["interval"][0] for z in b],[z["interval"][1] for z in b],color=color,alpha=.14)
    axes[1,0].set(title="E3 / precision and founder-specific geometry",ylabel="Mean signed logit power",xlabel="Generation")
    axes[1,1].set(title="E3 / exact output packet recurrence",ylabel="Fraction re-encoded identically",xlabel="Generation")
    axes[1,0].legend(fontsize=7)
    for ext in ("pdf","png"):
        fig.savefig(OUT/f"transformer_mechanisms.{ext}",dpi=260,bbox_inches="tight")
    plt.close(fig)


def finalize():
    coverage, rows=collect()
    e0,e1,e10=(group(rows,"E1",arm,g) for arm,g in (("FOUNDER",0),("R",1),("R",10)))
    modes=group(rows,"E3","Q4",10)
    histories=defaultdict(set)
    for r in group(rows,"E3","Q4"):
        histories[r["block"],r["mode"]].add(r["packet_hash"])
    stable=sum(len(v)==1 for v in histories.values())
    replays=load(OUT/"codec_replay.json")
    grafts=load(OUT/"GAUGE_GRAFTS.json")
    assert len(replays)==180 and len(grafts)==344
    assert all(r["matches_original_initialization"] for r in replays)
    reference = {(r["study"],r["id"]):r for r in rows if r["cohort"]=="confirmation" and r["label"]=="final"}
    replay_error = max(abs(r["scores"][1] - reference["E3",r["baseline_fit"]]["test_loss"])
                       for r in replays if r["arm"]=="packet_replay")
    graft_error = max(abs(r["base"]["scores"][1] - reference[r["study"],r["recipient_id"]]["test_loss"])
                       for r in grafts)
    assert replay_error < .0001 and graft_error < .0001
    arms = ("packet_replay","entropy_matched_dense","entropy_matched_shuffle","phase_swap","unrounded")
    replay_summary = []
    for g in (1,5,10):
        for arm in arms:
            matches = [r for r in replays if r["generation"]==g and r["arm"]==arm]
            sigma = np.mean([r["target_channel_remove_scores"][1]-r["opposite_channel_remove_scores"][1] for r in matches])
            replay_summary.append(f"| G{g} | {arm.replace('_',' ')} | {mean(matches,'signed_spectral'):+.4f} | "
                                  f"{sigma:+.4f} | {np.mean([r['scores'][1] for r in matches]):.5f} |")
    graft_summary = []
    for direction in (("R","Q4"),("Q4","R")):
        matches = [r for r in grafts if r["study"]=="E3" and r["generation"]==10
                   and (r["recipient"],r["donor"])==direction]
        vals = [np.mean([r[k]["signed_spectrum"] for r in matches]) for k in
                ("base","gain","readout_amplitude","readout_direction","readout")]
        graft_summary.append(f"| {direction[0]} receives {direction[1]} | "+" | ".join(f"{v:+.4f}" for v in vals)+" |")
    plot_atlas(rows)

    def tabulate(stages,items):
        return "\n".join("| "+heading+" | "+" | ".join(f"{mean(stage,key):.{precision}}" for stage in stages)+" |"
                         for key,heading,precision in items)

    path=OUT/"TRANSFORMER_MECHANISMS.md"
    summary=f"""# Transformer checkpoint mechanisms

Exhaustive file coverage comprises {coverage['rows']:,} saved checkpoints, consisting of
{coverage['final_checkpoints']:,} finals and {coverage['landmarks']:,} landmarks. All entries
used the complete 961-pair grid for algebra decomposition and the original held-out role
for intervention performance. All checkpoint paths and hashes match the closed corpus.

The linear readout sums contributions from 15 native frequency groups and the bias. The largest
logit reconstruction error was {max(r['readout_error'] for r in rows):.2g}. Uniform sum and
difference coordinates give two orthogonal main effects and a retained interaction residual.
The grouped Transformer can learn a nonzero interaction because token weights depend on inputs.

## Can the model solve arithmetic without dynamic attention or the feed-forward output?

Causal attention modifications alter the trained weighting and keep the remaining model fixed.
The positional-only variant drops the query/key score. Uniform uses equal weights across tokens.
The no-attention and no-feed-forward variants cut entire paths. No model was retrained for
this comparison. Exact native path ablation removes the corresponding eight-dimensional
group at readout. The input and site directions in the fitted analysis are trained on the
original training split. Interventions are distinct from optimization or architectural retraining.

| E1 held-out quantity | Founder | G1 soft | G10 soft |
|---|---:|---:|---:|
{tabulate((e0,e1,e10),(
    ('test_accuracy','Accuracy with learned attention','1%'),
    ('uniform_accuracy','Accuracy under uniform weights','1%'),
    ('position_only_accuracy','Accuracy under position-only weights','1%'),
    ('no_attention_accuracy','Accuracy with attention removed','1%'),
    ('no_ffn_output_accuracy','Accuracy with FFN output removed','1%'),
    ('target_native_damage','Preferred native removal damage (nats)','4f'),
    ('all_channel_shift_accuracy','Shifted answer from task branches','1%'),
    ('operation_interaction_fraction','Energy in sum-by-difference interaction','3%'),
))}

## Does the four-bit behavior repeat?

{stable}/{len(histories)} four-bit streams had identical packet files across G1-G10.
Mean G10 signed power was {mean(modes,'signed_spectrum'):+.4f}. Child predictions
re-encoded to their received G10 packet exactly in {mean(modes,'packet_reencodes'):.1%}
of streams. Continuous predictive KL to the received target was {mean(modes,'packet_predictive_kl'):.4f} nats
with the convention KL(received target || continuous prediction).

Exactly 180 matched exploratory replays held initialization and updates fixed. The
344 phase-frame grafts exchange the task-aligned native fundamental within each trained
frequency group. The remaining residue, including all other harmonics and nonlinear
attention interactions, stays with the recipient. These diagnostic interventions preserve
the frozen causal and statistical endpoints of the confirmatory analysis. Original held-out loss
was reproduced within {replay_error:.2g} nats for exact packet replay and within {graft_error:.2g} nats
from the ungrafted phase-frame control.

| Fork | Received packet | Signed spectral power | Native target minus alternate loss damage | Held-out loss (nats) |
|---|---|---:|---:|---:|
{chr(10).join(replay_summary)}

| G10 graft direction | Recipient | Donor gain only | Donor readout amplitude | Donor readout direction | Entire donor readout |
|---|---:|---:|---:|---:|---:|
{chr(10).join(graft_summary)}

These descriptive estimates average equally sized seed blocks. For grafts the original
recipient keeps all components outside the canonical harmonic fundamental, including
opposite-operation and nonadditive attention contributions.

- [Every checkpoint summary](CHECKPOINT_INDEX.csv)
- [Verified compressed atlas shards](coverage.json)
- [Matched codec replays](codec_replay.json)
- [Matched Transformer phase-frame grafts](GAUGE_GRAFTS.json)
- [Attention and native-channel figure](transformer_mechanisms.pdf)
"""
    path.write_text(summary,encoding="utf8")
    print(f"Verified all {len(rows):,} Transformer checkpoints and wrote {path}.")


if __name__=="__main__":
    finalize()
