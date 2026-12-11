"""Render the counterfactual, swap, and transfer figures."""
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

from mechanistic.plot_style import BLUE, GOLD, GREEN, GREY, MUTED, ORANGE, PALETTE, PURPLE
from mechanistic.plot_style import blocks, estimate, figure, file, panel, same_blocks, series


def replay(rows, plot_values):
    identifier = "04_counterfactual_packet_replays"
    fig, axes = figure(1, 3, (12.5, 5.4), "Packet geometry changes which native frequency the child uses",
                       "E3 · Effects relative to replaying the original 4-bit packet. Each fork uses the same initialization and training budget. n = 6 blocks.")
    arms = ("entropy_matched_dense","entropy_matched_shuffle","phase_swap","unrounded")
    labels = ("Entropy-matched dense", "Entropy-matched shuffle", "Frequency remap", "Unrounded teacher")
    specs = (
        ("signed_spectral", "Output signature", "Change in founder-signed power"),
        ("target_advantage", "Selective native-channel ablation", "Change in target-minus-alternate damage (nats)"),
        ("replay_loss", "Test cross-entropy", "Change in loss (nats)"),
    )
    gstyle = ((1, BLUE, "o"), (5, ORANGE, "s"), (10, GREEN, "D"))
    for ax, (key,title,xlabel), letter in zip(axes[0],specs,"ABC"):
        for gi,(generation,color,marker) in enumerate(gstyle):
            base = blocks([r for r in rows if r["generation"]==generation and r["arm"]=="packet_replay"], key)
            for i,(arm,name) in enumerate(zip(arms,labels)):
                variant=blocks([r for r in rows if r["generation"]==generation and r["arm"]==arm],key)
                d=same_blocks(variant,base)
                plot_values(identifier,letter,f"G{generation}: {name}",i,d)
                estimate(ax,i+(gi-1)*.22,d,f"{identifier}/{letter}/{generation}/{arm}",color,marker,horizontal=True)
        panel(ax,letter,title)
        ax.axvline(0,color=GREY,lw=.8)
        ax.set_yticks(range(4), labels if letter=="A" else [""]*4)
        ax.set_ylim(3.5,-.5)
        ax.set_xlabel(xlabel)
    for generation,color,marker in gstyle:
        axes[0,2].plot([],[],marker=marker,ls="",color=color,label=f"G{generation}",ms=5)
    axes[0,2].legend(loc="lower right", fontsize=8)
    file(fig,identifier)


def grafts(rows, plot_values):
    identifier = "05_canonical_frame_grafts"
    fig, axes = figure(1, 2, (11.7, 5.9), "The 4-bit preference travels with the readout",
                       "E3 G10 · 6 matched blocks per direction. The recipient retains its opposite-operation path and readout bias.")
    keys=("base","gain","readout_amplitude","readout_direction","readout","both")
    labels=("Recipient as trained","Donor kernel gain","Donor readout amplitude","Donor readout direction",
            "Full donor readout","Donor gain and readout")
    for ax,(recipient,donor,title),letter in zip(axes[0],
            (("R","Q4","Float32 recipient ← 4-bit donor"),("Q4","R","4-bit recipient ← float32 donor")),"AB"):
        selected=[r for r in rows if (r["study"],r["recipient"],r["donor"],r["generation"])==("E3",recipient,donor,10)]
        baseline=blocks([{**r,"value":r["base"]["signed_spectrum"]} for r in selected],"value")
        ax.axvline(float(np.mean(list(baseline.values()))),color=GREY,ls="--",lw=1.,label="Recipient mean")
        for i,(key,label,color) in enumerate(zip(keys,labels,(GREY,BLUE,GOLD,GREEN,ORANGE,PURPLE))):
            vals=blocks([{**r,"value":r[key]["signed_spectrum"]} for r in selected],"value")
            plot_values(identifier,letter,label,i,vals)
            m=estimate(ax,i,vals,f"{identifier}/{letter}/{key}",color,horizontal=True)
            ax.text(.358,i,f"{m:+.3f}",ha="right",va="center",color=color,fontsize=8.5)
        panel(ax,letter,title)
        ax.set_yticks(range(len(keys)),labels if letter=="A" else [""]*len(keys))
        ax.set_ylim(len(keys)-.5,-.5)
        ax.set_xlim(-.03,.37)
        ax.set_xlabel("Founder-signed power contrast")
    axes[0,1].legend(loc="upper center",bbox_to_anchor=(.5,-.17),fontsize=8)
    file(fig,identifier)


def swaps(rows, final_rows, plot_values):
    identifier = "06_reciprocal_teacher_swaps"
    fig,axes=figure(1,2,(10.7,5.45),"Teacher swaps redirect the output spectrum",
                    "E4 G5 · 6 independent blocks. Thin lines connect matched mode streams. Intervals summarize the average of both streams per block.")
    selected=final_rows(rows,"E4",generation=5)
    selected=[{**r,"native_selectivity":float(r["target_native_loss_damage"])-float(r["alternate_native_loss_damage"])}
              for r in selected]
    for ax,(key,heading,ylabel),letter in zip(axes[0],(
            ("signed_spectrum","Output frequency follows the swapped packet","Founder-signed power contrast"),
            ("native_selectivity","Causal damage by the original native channel","Original minus alternate removal loss (nats)")),"AB"):
        arms=("H","S","R","SWAP")
        labels=("Hard targets","Shuffled targets","Unswapped","Swapped")
        for mode,color,mark,offset in (("1",BLUE,"o",-.075),("7",ORANGE,"s",.075)):
            arm_rows={arm:[r for r in selected if r["mode"]==mode and r["arm"]==arm] for arm in arms}
            for i,arm in enumerate(arms):
                vals=blocks(arm_rows[arm],key)
                plot_values(identifier,letter,f"{labels[i]}, mode {mode}",i,vals)
                ax.scatter([i+offset]*len(vals),list(vals.values()),s=19,color=color,marker=mark,
                           alpha=.67,zorder=3,label=f"Founder mode {mode}" if i==0 else None)
            left,right=(blocks(arm_rows[arm],key) for arm in ("R","SWAP"))
            for b in sorted(set(left)&set(right)):
                ax.plot([2+offset,3+offset],[left[b],right[b]],color=color,lw=.9,alpha=.36,zorder=2)
        for i,arm in enumerate(arms):
            vals=blocks([r for r in selected if r["arm"]==arm],key)
            # Draw the pooled interval to the right of each pair of mode columns.
            estimate(ax,i+.28,vals,f"{identifier}/{letter}/{arm}",GREY,"D")
        ax.axhline(0,color=GREY,lw=.8)
        ax.set_xticks(range(4),labels,rotation=18,ha="right")
        ax.set_ylabel(ylabel)
        panel(ax,letter,heading)
    axes[0,0].legend(loc="upper left",fontsize=8,ncol=2)
    file(fig,identifier)


def transfer(rows, final_rows, plot_values):
    identifier="07_subtraction_transfer"
    fig,axes=figure(2,2,(10.8,7.9),"Subtraction learns the new operation even without a bridge",
                    "E6 · 6 independent blocks. The soft bridge carries more founder-specific output geometry. All four G5 subtraction arms reach 100% test accuracy.")
    arms=(("R","Addition continues",GREY,"--","s"),("BRIDGE","Soft bridge",BLUE,"-","o"),
          ("BRIDGE_H","Hard bridge",ORANGE,"-","^"),("BRIDGE_S","Shuffled bridge",PURPLE,":","D"),
          ("BRIDGE_N","No bridge",GREEN,"-.","v"))
    for ax,(key,heading,ylabel),letter in zip(axes[0],(
            ("correct_branch_fraction","Energy in the task-correct operation","Fraction of native branch energy"),
            ("signed_spectrum","Founder-aligned output geometry","Founder-signed power contrast")),"AB"):
        for arm,label,color,style,marker in arms:
            selected=final_rows(rows,"E6",arm)
            g=sorted({int(r["generation"]) for r in selected})
            v=[blocks([r for r in selected if int(r["generation"])==k],key) for k in g]
            series(ax,g,[plot_values(identifier,letter,label,k,b) for k,b in zip(g,v)],label,color,style,marker)
        ax.axvline(5,color=GREY,lw=.8,ls="--")
        ax.set_xticks([1,3,5,7,10])
        ax.set(xlabel="Generation  ·  subtraction starts at G5",ylabel=ylabel)
        panel(ax,letter,heading)
    axes[0,0].yaxis.set_major_formatter(PercentFormatter(1.))
    axes[0,1].legend(loc="upper right",fontsize=8)
    for ax,(heading,xlabel,key),letter in zip(axes[1],(
            ("Test cross-entropy at the switch","G5 subtraction loss (nats)","heldout_loss"),
            ("Does the preferred channel matter more?","G5 target-minus-alternate damage (millinats)",
             "native_selectivity")),"CD"):
        for i,(arm,label,color,_,marker) in enumerate(arms[1:]):
            box=final_rows(rows,"E6",arm,5)
            if key=="native_selectivity":
                box=[{**r,key:1000*(float(r["target_native_loss_damage"])-float(r["alternate_native_loss_damage"]))}
                     for r in box]
            v=blocks(box,key)
            plot_values(identifier,letter,label,i,v)
            estimate(ax,i,v,f"{identifier}/{letter}/{arm}",color,marker,horizontal=True)
        if letter=="D":
            ax.axvline(0,color=GREY,lw=.8)
        ax.set_yticks(range(4),[v[1] for v in arms[1:]] if letter=="C" else [""]*4)
        ax.set_ylim(3.55,-.55)
        ax.set_xlabel(xlabel)
        ax.xaxis.set_major_locator(MaxNLocator(6))
        panel(ax,letter,heading)
    file(fig,identifier)
