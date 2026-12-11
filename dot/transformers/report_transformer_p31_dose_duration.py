"""Render the frozen dose-duration endpoints, without rescoring any weights."""
import csv
import json
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformer_p31_dose_duration import ROOT

def main():
    d=ROOT
    a=json.loads((d/"analysis.json").read_bytes())
    audit=json.loads((d/"audit.json").read_bytes())
    heldout=json.loads((d/"heldout.json").read_bytes())
    cells=a["cells"]; comp=a["comparisons"]
    steps=(2700,5400,9000)
    arms=("none","light","heavy")
    names=dict(none="No packet",light="Light (.05)",heavy="Heavy (.35)")
    pct=lambda q:f"{100*q:.2f}%"
    fields=["acc","phase_exact","phase_mae","margin","harmonic_margin","residual_margin","spectral","causal","markers","joint"]
    with (d/"per_lineage.csv").open("w",encoding="utf8",newline="") as f:
        col=("root","mode","arm","step","sha",*[x+"_"+m for x in ("train","dev","test") for m in fields])
        w=csv.DictWriter(f,col);w.writeheader()
        for q in heldout["rows"]:
            row={k:q[k] for k in col[:5]}
            for x in ("train","dev","test"):row.update({x+"_"+m:q[x][m] for m in fields})
            w.writerow(row)
    fig,axes=plt.subplots(1,3,figsize=(11,3.55),layout="constrained")
    for arm,c in zip(arms,("#344d66","#167e70","#aa5827")):
        for ax,key,y,scale in zip(axes,("acc","phase_mae","residual_margin"),("Held-out accuracy (%)","Phase error (answer bins)","Residual margin (logits)"),(100,1,1)):
            for root in a["roots"]:
                q=[np.mean([h["test"][key] for h in heldout["rows"] if (h["root"],h["arm"],h["step"])==(root,arm,s)])*scale for s in steps]
                ax.plot(steps,q,color=c,alpha=.17)
            ax.plot(steps,[cells[f"{arm}_{s}"][key]*scale for s in steps],"o-",color=c,label=names[arm])
            ax.set(xticks=steps,xlabel="Optimizer updates",ylabel=y)
            ax.grid(alpha=.18)
    axes[0].axhline(90,color="#555555",ls=":",lw=.8)
    axes[0].set_ylim(0,103)
    axes[0].legend(frameon=False,fontsize=8)
    fig.savefig(d/"Dose_Duration.png",dpi=190)
    lines=["# Mod-31 Transformer accuracy: duration versus packet strength","",
           f"Five fresh independent root blocks. All {len(audit['hashes'])} planned weight snapshots replayed and hashed. Logged fit time: {audit['active_seconds']/60:.1f} minutes; max CPU/GPU training logit difference {audit['max_cpu_gpu_logit']:.3g}. Test remained sealed until audit. Reference founders averaged {pct(cells['founder_2700']['acc'])} test accuracy but had a privileged Fourier loss.","",
           "All children start from fresh matched weights and train on correct labels with just the packet coefficient changed. The no-packet child is shared across target modes; its arithmetic score is not duplicated as independent evidence. Each child is followed along a single 2,700 to 9,000 step path. This is an accuracy diagnostic, not a new ten-generation experiment. The 5,400 snapshot is descriptive.","",
           "| Dose | Updates | Train acc. | Test acc. | Phase exact | Phase error (bins) | Harmonic margin | Residual margin | Both markers | Joint ≥90% |",
           "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for arm in arms:
        for s in steps:
            c=cells[f"{arm}_{s}"]
            lines.append(f"| {names[arm]} | {s:,} | {pct(c['train_acc'])} | {pct(c['acc'])} | {pct(c['phase_exact'])} | {c['phase_mae']:.3f} | {c['harmonic_margin']:+.3f} | {c['residual_margin']:+.3f} | {c['marker_pass']}/{c['n']} | {c['joint_pass']}/{c['n']} |")
    lines+=["","Phase exact: argmax of the target harmonic alone. Margin: true-answer score minus strongest wrong answer under original logits, split into the target harmonic and residual parts. Joint requires unmodified accuracy ≥90% and both signed Fourier margins ≥0.02; phase and marker scores are distinct. Target mode labels on the zero-dose control are assessment labels only.","",
            "## Root-paired contrasts","",
            "| Contrast | Accuracy (pp) | Descriptive 95% bootstrap (pp) | Phase error shift (bins) | Positive root accuracy signs |",
            "| --- | --- | --- | --- | --- |"]
    pretty={"none_duration":"Duration, no packet","light_duration":"Duration, light","heavy_duration":"Duration, heavy",
            **{f"{q}_minus_none_{s}":f"{names[q]} minus no packet, {s:,}" for q in ("light","heavy") for s in (2700,9000)},
            "light_duration_interaction":"Duration gain: light minus no packet","heavy_duration_interaction":"Duration gain: heavy minus no packet"}
    for k,desc in pretty.items():
        n=comp[k]["acc"]
        lines.append(f"| {desc} | {100*n['mean']:+.2f} | [{100*n['lo']:+.2f}, {100*n['hi']:+.2f}] | {comp[k]['phase_mae']['mean']:+.3f} | {sum(x>0 for x in n['roots'])}/5 |")
    lines+=["","Intervals resample the five roots after averaging the two modes within root. They describe this sample, not 10 independent lineages. Signed spectral and causal results, complete matched root rows, and all checkpoint hashes are in the evidence archive. Changing duration does not isolate which optimizer mechanism drove any change; a packet-dose effect alone does not isolate wrong-answer relationships. No choice was made from test scores.","","![Accuracy, phase error and competing-logit margin](Dose_Duration.png)",""]
    lines[2:2]=[
        "## Readout",
        "",
        "More steps were enough for arithmetic without a packet: 56.57% to 98.57%. Light packets improved substantially on the same paths (30.71% to 79.14%) but still trailed the no-packet baseline by 19.43 points at 9,000 steps. Heavy packets were still at 36.71%, trailing the baseline at all five roots. Their 9-point gain with duration had a descriptive interval spanning zero. The result is about these training doses, not about Transformer capacity.",
        "",
        "The stronger packet sharpened the designated phase relative to the light packet, yet its mean residual contribution to the correct-vs-best-wrong margin stayed negative (-3.71 logits versus +2.17 for light at 9,000). The heavy arm met both preference thresholds in 9/10 lineages but did not reach 90% arithmetic in any. The light arm met both requirements in 5/10. In the zero-dose control the designated harmonic was arbitrary, so poor phase on that basis is not an arithmetic error; other mechanisms can solve the same task. These component margins characterize endpoints and are not an intervention that by itself establishes the cause of the dose penalty.",
        "",
        "For a fresh follow-up I would test a smaller coefficient or introduce the light packet only after a fixed arithmetic warm-up. Match the training budget and compare against both no packet and a wrong-answer-shuffled packet. The earlier 93.4% live-lineage result was on a different inheritance run, so it does not justify treating this cohort as having cleared the floor.",
        "",
    ]
    md=d/"Transformer_Mod31_Dose_Duration_Report.md"
    md.write_text("\n".join(lines),encoding="utf8")
    with ZipFile(d/"Transformer_Mod31_Dose_Duration_Evidence.zip","w",ZIP_DEFLATED) as z:
        for f in (md,d/"Dose_Duration.png",d/"per_lineage.csv",d/"audit.json",d/"heldout.json",d/"analysis.json",d/"manifest.json"):
            z.write(f,f.name)
        for f in ("TRANSFORMER_P31_DOSE_DURATION_PROTOCOL.md","transformer_p31_dose_duration.py","report_transformer_p31_dose_duration.py","run_transformer_p31_dose_duration.ps1"):
            z.write(f,"reproduction/"+f)
    with ZipFile(d/"Transformer_Mod31_Dose_Duration_Evidence.zip") as z: assert z.testzip() is None
if __name__=="__main__":main()
