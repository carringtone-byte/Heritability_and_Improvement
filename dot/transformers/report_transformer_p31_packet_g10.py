"""Render frozen held-out artifacts without running inference."""
import csv
from zipfile import ZIP_DEFLATED, ZipFile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformer_p31_packet_g10 import ROOT,D,ARMS,read

def render(base):
    a=read(base/"analysis.json"); audit=read(base/"audit.json")
    rr=read(base/"heldout.json")["rows"]
    gs=sorted(int(g) for g in a["means"] if int(g)>0); last=str(gs[-1])
    lines=["# Mod-31: ten-generation Fourier inheritance","",
           f"Audited {len(audit['hashes'])} weight paths before opening held-out scores. Active fit time {audit['active_seconds']/3600:.2f} hours. All weights retained locally.","",
           "Each child starts from fresh weights. Only the parent’s probabilities for five arithmetic examples cross the generation boundary. Early exposure ends at step 3,600; continuous lasts all 9,000 steps. Replay uses the founder at each generation; shuffle permutes wrong-answer probabilities while preserving correct mass.","",
           f"## Generation {last}","",
           "| Arm | Accuracy | Arithmetic gate | Spectral margin | Deletion margin (nats) | Marker gate | Joint gate |",
           "| --- | --- | --- | --- | --- | --- | --- |"]
    for arm in ARMS:
        q=a["means"][last][arm]; c=q["checks"]; n=c["n"]
        lines.append(f"| {arm} | {q['acc']['mean']:.2%} | {c['arithmetic']}/{n} | {q['spectral']['mean']:+.4f} | {q['causal']['mean']:+.4f} | {c['marker']}/{n} | {c['joint']}/{n} |")
    lines+=["","## Paired endpoint contrasts","",
            "| Early live minus | Accuracy (pp) | Spectral margin | Deletion margin (nats) |",
            "| --- | --- | --- | --- |"]
    def fmt(q,s):return f"{s*q['mean']:+.3f} [{s*q['interval'][0]:+.3f}, {s*q['interval'][1]:+.3f}]"
    for arm in ARMS[1:]:
        q=a["contrasts"][last]["early_live_minus_"+arm]
        lines.append(f"| {arm} | {fmt(q['acc'],100)} | {fmt(q['spectral'],1)} | {fmt(q['causal'],1)} |")
    lines+=["","Intervals are descriptive 95% paired bootstrap intervals across independent seed roots. Modes within a root are not independent replicates. Passing the joint gate requires 90% accuracy plus both signed margins of at least .02. Early vs continuous changes total exposure as well as timing. This tests preference inheritance, not recursive self-improvement.","",
            "## Joint passes by generation","","| Generation | Early live | Continuous live | Early replay | Early shuffled |","| --- | --- | --- | --- | --- |"]
    for g in gs:
        qq=a["means"][str(g)]
        lines.append(f"| {g} | "+" | ".join(f"{qq[arm]['checks']['joint']}/{qq[arm]['checks']['n']}" for arm in ARMS)+" |")
    lines+=["","![Accuracy and both Fourier measures by generation](Packet_G10.png)",""]
    report=base/"Transformer_Mod31_Packet_G10_Report.md"
    report.write_text("\n".join(lines),encoding="utf8")
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout="constrained")
    colors=("#0d766e","#293e56","#b85926","#8a699b")
    for ax,key,title,gate in zip(axes.flat,("acc","spectral","causal","joint"),("Held-out arithmetic (%)","Signed spectral margin","Signed deletion margin (nats)","Joint pass rate (%)"),(90,.02,.02,None)):
        for arm,color in zip(ARMS,colors):
            rows=[a["means"][str(g)][arm][key] for g in gs]
            scale=100 if key in ("acc","joint") else 1
            ax.plot(gs,[scale*r["mean"] for r in rows],marker="o",markersize=3,label=arm.replace("_"," "),color=color)
            ax.fill_between(gs,[scale*r["interval"][0] for r in rows],[scale*r["interval"][1] for r in rows],color=color,alpha=.09)
        if gate is not None:ax.axhline(gate,color="#777",ls=":",lw=1)
        ax.set(title=title,xticks=gs,xlabel="Generation")
        ax.spines[["top","right"]].set_visible(False)
    axes[0,0].legend(fontsize=8,ncols=2)
    fig.savefig(base/"Packet_G10.png",dpi=150)
    with (base/"per_lineage.csv").open("w",newline="",encoding="utf8") as f:
        fields=list(rr[0]["test"]); first=["root","mode","generation","arm","path","sha"]
        w=csv.DictWriter(f,fieldnames=first+fields);w.writeheader()
        for r in rr:w.writerow(dict(**{k:r[k] for k in first},**r["test"]))
    with ZipFile(base/"Transformer_Mod31_Packet_G10_Evidence.zip","w",ZIP_DEFLATED) as z:
        for n in ("analysis.json","audit.json","manifest.json","heldout.json","per_lineage.csv",report.name,"Packet_G10.png"):
            z.write(base/n,n)
        for n in ("transformer_p31_packet_g10.py","transformer_p31_packet_timing.py","transformer_p31_dose_duration.py","transformer_e1.py","transformer_calibration.py","transformer_e2_candidate.py","run_transformer_p31_packet_g10.ps1","TRANSFORMER_P31_PACKET_G10_PROTOCOL.md","report_transformer_p31_packet_g10.py"):
            z.write(D/n,"reproduce/"+n)
if __name__=="__main__":
    import sys
    render(ROOT.with_name(ROOT.name+"_smoke") if "--smoke" in sys.argv else ROOT)
