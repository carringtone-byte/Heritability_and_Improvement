"""Build report from the locked packet-timing endpoints without new inference."""
import csv,json
from zipfile import ZipFile,ZIP_DEFLATED
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D=Path("transformer_runs/p31_packet_timing")
LABEL={"none":"No packet","early":"Early light","continuous":"Continuous light","late":"Late light",
       "late_shuffle":"Late shuffled","warm":"Warm 5,400","prefix":"Early 3,600","founder":"Founder"}
ARMS=("none","early","continuous","late","late_shuffle")
def load(f):return json.loads((D/f).read_bytes())
def main():
    a=load("analysis.json"); h=load("heldout.json"); audit=load("audit.json")
    m=a["means"]; p=a["paired"];rows=h["rows"];roots=a["roots"]
    assert len(roots)==5 and len(audit["hashes"])==70 and len(rows)==80
    pct=lambda v:f"{100*v:.2f}%"
    all_keys=list(rows[0]["test"])
    with (D/"per_lineage.csv").open("w",newline="",encoding="utf8") as f:
        core=["root","mode","arm","path","sha"]
        cols=core+[f"{sp}_{k}" for sp in ("test","dev","train") for k in all_keys]
        w=csv.DictWriter(f,cols);w.writeheader()
        for r in rows:w.writerow({k:r[k] for k in core}|{f"{sp}_{k}":r[sp][k] for sp in ("test","dev","train") for k in all_keys})
    fig,axs=plt.subplots(1,3,figsize=(11,3.4),layout="constrained")
    for ax,k,scale,gate,name in zip(axs,("acc","spectral","causal"),(100,1,1),(90,.02,.02),
                                    ("Held-out accuracy (%)","Signed spectral margin","Signed deletion margin (nats)")):
        for i,arm in enumerate(ARMS):
            vs=[np.mean([r["test"][k] for r in rows if r["root"]==s and r["arm"]==arm])*scale for s in roots]
            ax.scatter(i+np.linspace(-.16,.16,5),vs,color="#859caa",s=16,alpha=.65)
            ax.scatter(i,m[arm][k]*scale,s=49,marker="D",color="#10776d" if arm=="late" else "#25415d")
        ax.axhline(gate,color="#bd5936",ls=":",lw=1)
        ax.set(xticks=range(len(ARMS)),xticklabels=["None","Early","Continuous","Late","Late shuffled"],ylabel=name)
        ax.tick_params(axis="x",labelrotation=28)
        ax.grid(axis="y",alpha=.18)
    fig.savefig(D/"Packet_Timing.png",dpi=190)
    lines=["# Does a late Fourier packet preserve modular arithmetic?","",
           f"Five fresh mod-31 paired roots. All 70 planned weights verified before held-out scoring; replay max absolute training-logit error {audit['max_logit_err']:.3g}. Active fit time {audit['active_seconds']/60:.1f} minutes. All weights are retained locally.","",
           "The child learns correct arithmetic in all arms. Early and late both get 3,600 light-packet updates at .05 during the same 9,000-step training budget. Late shares the step-5,400 arithmetic weights and AdamW optimizer state with the zero-dose path and its shuffled comparison. Early and continuous share the first 3,600 updates. The shuffle changes only the identity of plausible wrong answers, keeping correct mass and the row probability multiset. Switches were fixed before training, regardless of a given seed's arithmetic readiness.","",
           "## Endpoints","",
           "| Arm | Test accuracy | Arithmetic >=90% | Signed spectral | Signed deletion (nats) | Phase error (bins) | Residual margin (logits) | Marker passes | Joint passes |",
           "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for k in (*ARMS,"warm","prefix","founder"):
        r=m[k];n=r["n"]
        lines.append(f"| {LABEL[k]} | {pct(r['acc'])} | {r['acc_pass']}/{n} | {r['spectral']:+.4f} | {r['causal']:+.4f} | {r['phase_mae']:.3f} | {r['residual_margin']:+.3f} | {r['marker_pass']}/{n} | {r['joint']}/{n} |")
    lines+=["","Counts are root/mode records, not independent seeds; arithmetic for no packet and warm uses the same five models scored twice against two target labels. Joint means arithmetic >=90% and both margins >=.02. In the zero-packet arm the target frequency is only an evaluation label. Founders were directly optimized for Fourier behavior, unlike the children. In the chart, small dots are root averages, diamonds are grand means, and dotted lines are the gates.","",
            "## Matched differences","",
            "| Contrast | Accuracy delta (pp) | Descriptive 95% interval (pp) | Spectral delta | Deletion delta (nats) |",
            "| --- | --- | --- | --- | --- |"]
    for key,row in p.items():
        a,b=key.split("_minus_"); acc=row["acc"];lo,hi=acc["interval"]
        lines.append(f"| {LABEL[a]} minus {LABEL[b]} | {100*acc['delta']:+.2f} | [{100*lo:+.2f}, {100*hi:+.2f}] | {row['spectral']['delta']:+.4f} | {row['causal']['delta']:+.4f} |")
    lines+=["","Late minus early isolates when the same number of packet updates occur. Late minus continuous does not isolate timing from amount of exposure. Late minus late shuffled asks whether the pattern of wrong-answer probabilities matters after warm-up. The paired intervals resample five root blocks, not ten independent models. This is one founder-to-child step under a fixed schedule, not a test of ten-generation survival. Phase error and residual margins diagnose output behavior; they do not by themselves identify which internal weights cause it.","","![Accuracy and preference across schedules](Packet_Timing.png)",""]
    md=D/"Transformer_Mod31_Packet_Timing_Report.md"
    md.write_text("\n".join(lines),encoding="utf8")
    with ZipFile(D/"Transformer_Mod31_Packet_Timing_Evidence.zip","w",ZIP_DEFLATED) as z:
        for f in (md,D/"Packet_Timing.png",D/"per_lineage.csv",D/"audit.json",D/"heldout.json",D/"analysis.json",D/"manifest.json"):z.write(f,f.name)
        for f in ("TRANSFORMER_P31_PACKET_TIMING_PROTOCOL.md","transformer_p31_packet_timing.py","report_transformer_p31_packet_timing.py","run_transformer_p31_packet_timing.ps1"):z.write(f,"reproduction/"+f)
    with ZipFile(D/"Transformer_Mod31_Packet_Timing_Evidence.zip") as z:assert z.testzip() is None
if __name__=="__main__":main()
