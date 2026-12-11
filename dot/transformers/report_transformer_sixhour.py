"""Finish the capped report from the frozen E5 analysis and weight inventory."""
import csv
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R=Path("transformer_runs")
D=R/"sixhour_final_report"
E5=R/"e5_sixhour_bank"
a=json.loads((E5/"analysis.json").read_bytes())
locked=json.loads((E5/"locked_policy.json").read_bytes())
roots=a["roots"]
arm_names=["Unchanged start","Frozen G0","Learned G10","G10 shuffled scores"]
assert a["metrics"]==["accuracy","spectral","causal","retention","utility"]
assert a["arms"]==["start","frozen_g0","learned_g10","shuffled_g10"]
rows=list(csv.DictReader((D/"checkpoint_inventory.csv").open(encoding="utf8")))
fit_count=sum(r["path_relative_to_transformer_runs"].startswith("e5_sixhour_bank/") and
              "/updater_" not in r["path_relative_to_transformer_runs"] for r in rows)
assert len(locked["updaters"])==11
ts=json.loads((E5/"seconds.json").read_bytes())
means=np.array(a["mean"])
d=np.array(a["root_differences"])
v=np.array(a["root_values"])
n=len(roots)
assert n>=2 and fit_count>=68*n and np.allclose(d,v[:,2]-v[:,1])
lo,hi=np.array(a["exploratory_bootstrap"])
contrast_shuffle=means[2]-means[3]
contrast_start=means[2]-means[0]
positive=np.sum(d[:,4]>0)
fig,(ax,bx)=plt.subplots(1,2,figsize=(10.5,3.7),layout="constrained")
for vals in v:
    ax.plot(vals[:,0]*100,vals[:,2],"o-",color="#818d98",alpha=.24,linewidth=.7)
offsets=[(-8,-15),(-26,12),(7,-17),(-58,-18)]
for i,name in enumerate(["Start","Frozen G0","Learned G10","Shuffled G10"]):
    x,y=means[i,[0,2]]*np.array([100,1])
    ax.scatter(x,y,s=44,zorder=4,color=["#645766","#325e82","#137870","#b16323"][i])
    ax.annotate(name,(x,y),xytext=offsets[i],textcoords="offset points",fontsize=8)
ax.margins(.22,.23)
ax.set(xlabel="Expected held-out arithmetic (%)",ylabel="Expected signed deletion (nats)",
       title="A  |  Same recipe bank and assessment starts")
ax.grid(alpha=.22)
xx=np.arange(n)
bx.axhline(0,color="#333333",lw=.7)
bx.plot(xx,d[:,4],"o",color="#137870",label="Paired root")
bx.errorbar(n,d[:,4].mean(),yerr=[[d[:,4].mean()-lo[4]],[hi[4]-d[:,4].mean()]],fmt="s",
            color="#325e82",capsize=4,label="Mean and descriptive 95% interval")
bx.set_xticks([*xx,n],[*[str(r) for r in roots],"Mean"],rotation=28)
bx.set(ylabel="Learned G10 minus frozen G0 utility",title="B  |  Root-paired updater contrast")
bx.grid(axis="y",alpha=.22)
fig.savefig(D/"E5_common_start.png",dpi=185)
plt.close(fig)

def pct(x):
    return f"{100*x:.2f}%"

def delta(x):
    return f"{x:+.5f}"

section=f"""
## E5 | Did the updater improve on fresh starts?

This small modulus-31 experiment tests whether a learned update rule outperforms its own frozen initialization on new roots. It is distinct from E2's programmed search and from the earlier non-Transformer updater experiment. Each of {n} complete root pairs provides separate training and assessment stocks with modes 1 and 7. The recipe bank crosses two learning rates, two weight decays, and two five-row training packets. Separate initialization replicas provide feedback (validation) and outcomes (held-out). The G10 kernel is fitted on training roots only over ten epochs. It does not design its own meta-optimizer or produce a new recipe outside the eight candidates.

On each assessment episode all operators see the same fresh starting policy, three probed recipes, and feedback budget. Only the shuffled-score control changes the assignment of the same scores to recipe IDs. The model and policy hashes were frozen before assessment replica B test scoring. Values are expectations over recipe weights, not accuracy of the single best recipe. The two modes and 64 episodes per mode do not inflate the independent sample size above {n} roots. Marker retention means both signed Fourier margins reach 0.02; this utility does not impose a 90% accuracy floor.

| Policy | Arithmetic | Signed spectrum | Signed deletion (nats) | Marker retention | Utility |
| --- | --- | --- | --- | --- | --- |
"""
for name,(acc,sp,ca,keep,u) in zip(arm_names,means,strict=True):
    section+=f"| {name} | {pct(acc)} | {sp:.4f} | {ca:.4f} | {pct(keep)} | {u:.5f} |\n"
section+=f"""
Utility = 0.8 times arithmetic + 0.2 times marker retention. G10 minus frozen G0 was {delta(d[:,4].mean())} [{delta(lo[4])}, {delta(hi[4])}] with {positive}/{n} paired roots positive. The common starting utility cancels in that comparison. G10 minus unchanged start was {delta(contrast_start[4])}; G10 minus shuffled-score G10 was {delta(contrast_shuffle[4])}. These means compare different controls and answer different questions. All intervals are descriptive percentile bootstraps over roots, not evidence from independent starts or a guarantee of replication.

All four policies showed 100% retention on the binary marker test. Under this saturated measure the utility gain is entirely an arithmetic gain, not evidence that the updater strengthened the inherited mechanism. Expected accuracy rose by {100*d[:,0].mean():.2f} percentage points [{100*lo[0]:+.2f}, {100*hi[0]:+.2f}], from {pct(means[1,0])} to {pct(means[2,0])}. Signed spectral power changed by {delta(d[:,1].mean())}, and signed deletion by {delta(d[:,2].mean())} nats; both descriptive intervals cross zero. Accuracy remains far below the 90% competence criterion; even the best individual assessment recipe fit scored 85.71% on held-out arithmetic. Five of five positive signs is encouraging, but at five roots the smallest two-sided exact sign-test p-value is 0.0625 under independent fair signs. We did not demonstrate robust gains at competent accuracy or across moduli.

| Assessment root | Arithmetic change (pp) | Spectral change | Deletion change (nats) | Retention change (pp) | Utility change |
| --- | --- | --- | --- | --- | --- |
"""
for root,(acc,sp,ca,keep,u) in zip(roots,d,strict=True):
    section+=f"| {root} | {100*acc:+.3f} | {sp:+.4f} | {ca:+.4f} | {100*keep:+.3f} | {delta(u)} |\n"
section+=f"""
![E5 arithmetic-dependence tradeoffs and paired utility contrast](E5_common_start.png)

## Reproduction and decision

The six-hour budget was for additional computation, not an elapsed-time target. E2 reused archived fits and added 122; E3 logged 65.9 fit minutes before stopping ahead of its third paired block; E4 only reused already saved trajectories. E5 retained {fit_count} trained Transformer weights and 11 updater snapshots, with {sum(ts.values())/60:.1f} minutes of logged fit time. The manifest records {len(rows):,} paths across E2, E3, E5 and the preserved original E2 run, including aliases to archived weights; this is not a count of unique fits. The earlier E1 audits are separate. The evidence archive contains the manifests and plots; large weight files remain in their original local folders.

For the paper, replicate the controlled blend and repair on fresh roots, report both causal margins and exact phase interventions, and include long-run one-hot, frozen and global-random controls. Scale only once arithmetic clears a fixed readiness gate across seeds, with measured compute and effective orbit coverage. Keep the full order/parity transfer, splice sequences and modulus-level inference for that budget. A gain in the fixed recipe bank can justify stronger common-start tests at matched compute and on unseen recipe families; by itself it cannot establish recursive improvement of the updater's own learning procedure.
"""
md=D/"Transformer_RSI_Six_Hour_Report.md"
core=Path("TRANSFORMER_SIX_HOUR_REPORT_CORE.md").read_text(encoding="utf-8-sig")
core=core.replace("The learned-updater assay below tests only a fixed toy recipe bank.", f"In the fixed-bank updater test, G10 improved accuracy from {pct(means[1,0])} to {pct(means[2,0])} under matched feedback ({positive}/{n} roots positive). All policies cleared both binary preference thresholds; accuracy remained low, and this was not a test of recursive improvement of the learning rule itself.")
md.write_text(core.rstrip()+"\n"+section,encoding="utf8")
with ZipFile(D/"Transformer_RSI_Six_Hour_Evidence.zip","w",ZIP_DEFLATED) as z:
    for folder, names in {
        "e2_sixhour_pilot":["search.json","test.json","analysis.json","provenance_audit.json","manifest.json"],
        "e3_sixhour":["analysis.json","heldout.json","endpoints.csv","manifest.json","times.json"],
        "e5_sixhour_bank":["bank_dev.json","heldout.json","locked_policy.json","analysis.json","seconds.json"],
        "sixhour_final_report":[md.name,"checkpoint_inventory.csv","E5_common_start.png"],
        "sixhour_e4":[p.name for p in sorted((R/"sixhour_e4").iterdir()) if p.suffix in {".csv",".json",".png"}]
    }.items():
        for name in names:
            z.write(R/folder/name,f"{folder}/{name}")
    for name in ("TRANSFORMER_SIX_HOUR_PLAN.md","TRANSFORMER_SIX_HOUR_E3_PROTOCOL.md",
                 "TRANSFORMER_SIX_HOUR_E5_PROTOCOL.md","TRANSFORMER_SCALING_PROTOCOL.md",
                 "transformer_sixhour_e5_bank.py","transformer_sixhour_e5_updater.py",
                 "inventory_transformer_sixhour.py","report_transformer_sixhour.py",
                 "render_transformer_sixhour.py","TRANSFORMER_SIX_HOUR_REPORT_CORE.md"):
        z.write(name,"reproduction/"+name)
    z.writestr("README.txt","Open sixhour_final_report/Transformer_RSI_Six_Hour_Report.md with the archive folder layout intact. The checkpoint inventory paths are relative to the local transformer_runs folder. The archive contains no model weights.")
with ZipFile(D/"Transformer_RSI_Six_Hour_Evidence.zip") as z:
    assert z.testzip() is None
print(a)
