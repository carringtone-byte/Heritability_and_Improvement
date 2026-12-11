"""Read-only E4 analysis of closed runs; no fresh initialization or training."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

D=Path(__file__).resolve().parent
RUN=D/"transformer_runs"
OUT=RUN/"sixhour_e4"


def read(p):
    return json.loads(p.read_bytes())


def frontier(a):
    # Maximize all columns; exact ties remain nondominated.
    return ~((a[:,None]>=a[None]).all(-1)&(a[:,None]>a[None]).any(-1)).any(0)


def summarize(data, tag, names, seed):
    names=list(names)
    keys=sorted(data[names[0]])
    assert all(sorted(data[n])==keys for n in names)
    a=np.array([[data[n][i] for n in names] for i in keys])
    assert a.shape==(len(keys),len(names),3), a.shape
    rng=np.random.default_rng(seed)
    draws=a[rng.integers(len(keys),size=(5000,len(keys)))].mean(1)
    center=a.mean(0)
    lo,hi=np.quantile(draws,[.025,.975],axis=0)
    front=frontier(center)
    fprob=np.array([frontier(b) for b in draws]).mean(0)
    points=[]
    for j,n in enumerate(names):
        points.append(dict(arm=n,root_count=len(keys),mean=center[j].tolist(),
                           lower=lo[j].tolist(),upper=hi[j].tolist(),
                           nondominated=bool(front[j]),bootstrap_front_share=float(fprob[j]),
                           root_values=a[:,j].tolist()))
    (OUT/f"{tag}.json").write_text(json.dumps(dict(metrics=["accuracy","signed_spectral","signed_causal"],
                                    roots=keys, rows=points),indent=2),encoding="utf8")
    with (OUT/f"{tag}.csv").open("w",newline="",encoding="utf8") as f:
        wr=csv.writer(f)
        wr.writerow(("condition","root","accuracy","signed_spectral","signed_causal"))
        for j,n in enumerate(names):
            wr.writerows((n,root,*a[r,j]) for r,root in enumerate(keys))
    fig, axs=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    for col,ax in enumerate(axs,1):
        for j,n in enumerate(names):
            x,y=100*center[j,0],center[j,col]
            ax.errorbar(x,y,xerr=[[100*(center[j,0]-lo[j,0])],[100*(hi[j,0]-center[j,0])]],
                        yerr=[[center[j,col]-lo[j,col]],[hi[j,col]-center[j,col]]],
                        fmt="D" if front[j] else "o",ms=6,alpha=.8,
                        color=plt.cm.tab10(j%10),label=n if col==1 else None)
        ax.set(xlabel="Held-out arithmetic accuracy (%)",
               ylabel=("Signed spectral preference" if col==1 else "Signed deletion preference (nats)"))
        ax.grid(alpha=.2)
    axs[0].legend(fontsize=8)
    fig.suptitle(tag.replace("_"," ")+" | diamonds: three-metric nondominated")
    fig.savefig(OUT/f"{tag}.png",dpi=170)
    plt.close(fig)
    print(tag, [n for j,n in enumerate(names) if front[j]])


def score(row,k):
    s=1 if k==1 else -1
    return np.array([row["accuracy"],s*row["spectral"],s*row["causal"]])


def fold(rows):
    data={}
    for w,k,n,q in rows:
        data.setdefault(n,{}).setdefault(w,[]).append(score(q,k))
    return {n:{w:np.mean(v,axis=0) for w,v in roots.items()} for n,roots in data.items()}


def e2():
    p=RUN/"e2_sixhour_pilot"
    a=read(p/"analysis.json")
    t=read(p/"test.json")["roots"]
    assert a["verified"]==1000 and a["nroots"]==4
    c=fold((r["root"],r["mode"],r["arm"],r["rounds"][-1]["score"]) for r in t)
    f=fold((r["root"],r["mode"],"".join(map(str,k["cell"])),k["score"]) for r in t
           if r["arm"]=="adaptive" for k in r["factorial"])
    summarize(c,"E2_G10_controller_frontier",c,711531)
    summarize(f,"E2_factorial_frontier",sorted(f),711541)


def scale():
    p=RUN/"arithmetic_scaling_report"/"arithmetic_scaling.csv"
    with p.open(newline="",encoding="utf8") as f:
        rows=list(csv.DictReader(f))
    fig, (a,b)=plt.subplots(1,2,figsize=(10,4.3),layout="constrained")
    mods=sorted({int(r["modulus"]) for r in rows})
    for j,t in enumerate((1500,3000,6000)):
        summary=[]
        for m in mods:
            q=[r for r in rows if int(r["step"])==t and int(r["modulus"])==m]
            assert len(q)==3
            v=[float(r["accuracy"])*100 for r in q]
            gap=[float(r["uniform_loss_gap"])/np.log(m) for r in q]
            a.scatter([m]*3,v,color=plt.cm.tab10(j),s=14,alpha=.55)
            b.scatter([m]*3,gap,color=plt.cm.tab10(j),s=14,alpha=.55)
            summary.append((m,np.mean(v),np.mean(gap)))
        x,y,z=np.array(summary).T
        a.plot(x,y,marker="o",color=plt.cm.tab10(j),label=f"{t:,} steps")
        b.plot(x,z,marker="o",color=plt.cm.tab10(j))
    a.plot(mods,[100/m for m in mods],linestyle=":",color=".3",label="Uniform chance")
    a.axhline(90,ls="--",color=".55",label="Per-seed readiness floor")
    a.legend(fontsize=8)
    a.set_ylabel("Development arithmetic accuracy (%)")
    b.set_ylabel("Fraction of uniform log loss removed")
    b.axhline(0,ls=":",color=".3")
    for ax in (a,b):
        ax.set_xscale("log",base=2)
        ax.set_xticks(mods,labels=[str(m) for m in mods])
        ax.set_xlabel("Modulus")
        ax.grid(alpha=.2)
    fig.suptitle("Arithmetic at fixed updates | three seeds per modulus, no test scoring")
    fig.savefig(OUT/"E4_fixed_budget_by_modulus.png",dpi=170)
    plt.close(fig)


def e3():
    p=RUN/"e3_sixhour"/"heldout.json"
    if not p.exists():
        return
    rows=read(p)["scored"]
    if not rows:
        return
    c=fold((r["root"],r["mode"],r["arm"],r["outcome"]) for r in rows)
    for n, subset in (("blend",[a for a in c if a.startswith("live_")]),
                      ("repair",[a for a in c if a.startswith("withdrawal_then_")])):
        summarize(c,f"E3_{n}_frontier",subset,719982)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    assert frontier(np.array([[1,1,1],[0,1,1],[2,0,1],[2,0,1]])).tolist()==[True,False,True,True]
    scale()
    e2()
    e3()
