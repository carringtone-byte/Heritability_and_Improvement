"""Frozen mod-31 dose × duration diagnostic. Whole-orbit split; no test during training."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F

from transformer_calibration import ArithmeticTransformer, label, split
from transformer_e1 import D,P,T,basis,evaluate,handoff,phase,project,savejson,savept
from transformer_e2_candidate import digest,model_from

ROOT=D/"transformer_runs"/"p31_dose_duration"
SEEDS=((981127,983141),(981151,983159),(981173,983179),(981193,983191),(981209,983213))
DOSES={"none":0.,"light":.05,"heavy":.35}
CFG=dict(roots=SEEDS, endpoints=[2700,5400,9000], founder_steps=2700, lr=.003, wd=1.,
         width=96, frac=.72, doses=DOSES, device="cuda", child_seed_offset=19081)

def design(x):
    y=label(x,P)
    z=handoff(x)
    assert len(torch.unique(label(z,P)))==5
    return [int(torch.nonzero((x==v).all(-1))[0,0]) for v in z]

def path(d,name,step):
    return d/f"{name}_{step:05d}.pt"

def recipes(d,c,device):
    out=[(0,"none",0.,None,None)]
    for k in (1,7):
        f=path(d,f"founder{k}",c["founder_steps"])
        ck=torch.load(f,map_location=device,weights_only=True)
        assert ck["kind"]=="founder" and ck["mode"]==k
        for name in ("light","heavy"):
            out.append((k,f"k{k}_{name}",DOSES[name],ck["packet"].to(device),digest(f)))
    return out

@torch.no_grad()
def stats(m,x,k):
    z=m(x).double(); y=label(x,P)
    b=basis(k,z)
    A=z@b; Q=b[y]
    t=torch.atan2(A[:,1],A[:,0])-torch.atan2(Q[:,1],Q[:,0])
    dist=torch.atan2(t.sin(),t.cos()).abs()*P/(2*np.pi)
    orig=evaluate(m,x)
    sign=1 if k==1 else -1
    r=torch.arange(len(y),device=y.device)
    j=z.scatter(1,y[:,None],-float("inf")).argmax(1)
    targ=A@b.T
    # Use the strongest baseline wrong answer for both component margins.
    dm=targ[r,y]-targ[r,j]
    mrg=z[r,y]-z[r,j]
    return dict(acc=orig["accuracy"],correct=orig["correct"],n=orig["n"],ce=orig["ce"], spectral=sign*orig["spectral"],
          causal=sign*orig["causal"], phase_mae=float(dist.mean()),
          phase_exact=float((targ.argmax(-1)==y).float().mean()),margin=float(mrg.mean()),
          harmonic_margin=float(dm.mean()),residual_margin=float((mrg-dm).mean()),
          overturn=int(((targ.argmax(-1)==y)&(z.argmax(-1)!=y)).sum()),
          rescue=int(((targ.argmax(-1)!=y)&(z.argmax(-1)==y)).sum()),
          markers=bool(sign*orig["spectral"]>=.02 and sign*orig["causal"]>=.02),
          joint=bool(orig["accuracy"]>=.90 and sign*orig["spectral"]>=.02 and sign*orig["causal"]>=.02))

def fit(folder,tr,va,ids,c,root,k,name,dose,packet=None,source=None,found=False):
    ends=[c["founder_steps"]] if found else c["endpoints"]
    seed=root if found else root+c["child_seed_offset"]
    spec=dict(root=root,seed=seed,mode=k,name=name,dose=dose,ids=ids,source=source,kind="founder" if found else "child")
    completed=[t for t in ends if path(folder,name,t).is_file()]
    assert completed==ends[:len(completed)]
    if completed==ends:
        return
    torch.manual_seed(seed)
    device=tr.device
    m=ArithmeticTransformer(P,c["width"],4,"relu").to(device)
    if found: project(m,k)
    opt=torch.optim.AdamW(m.parameters(),lr=c["lr"],weight_decay=c["wd"],fused=tr.is_cuda)
    start=0
    if completed:
        prev=torch.load(path(folder,name,completed[-1]),map_location=device,weights_only=True)
        assert all(prev[x]==y for x,y in spec.items())
        assert packet is None or torch.equal(prev["incoming"],packet)
        m.load_state_dict(prev["model"]);opt.load_state_dict(prev["optimizer"]);start=prev["step"]
    t0=time.monotonic()
    y=label(tr,P)
    ideal=5*(k*phase(y)).cos() if found else None
    for step in range(start+1,max(ends)+1):
        opt.zero_grad(set_to_none=True)
        z=m(tr)
        if found:
            loss=(z-z.mean(-1,keepdim=True)-ideal).square().mean()
        else:
            loss=F.cross_entropy(z,y)
            if packet is not None:
                loss=loss-dose*T*T*(packet*(z[ids]/T).log_softmax(-1)).sum(-1).mean()
        loss.backward();opt.step()
        if found: project(m,k)
        if step in ends:
            with torch.no_grad():
                z=m(tr)
                vk=(1,7) if k==0 else (k,)
                rec=dict(spec,step=step,model=m.state_dict(),optimizer=opt.state_dict(),
                         incoming=packet,packet=(z[ids]/T).softmax(-1) if found else None,
                         logits=z.cpu(),dev={str(j):stats(m,va,j) for j in vk},
                         seconds=time.monotonic()-t0)
                savept(path(folder,name,step),rec)
                t0=time.monotonic()
            print(root,name,step,round(rec["seconds"],2),[round(v["acc"],4) for v in rec["dev"].values()],flush=True)

def train(base,c):
    assert not (base/"audit.json").exists() and not (base/"heldout.json").exists()
    base.mkdir(exist_ok=True)
    mf=base/"manifest.json"
    expect=json.loads(json.dumps(c))
    if mf.exists(): assert json.loads(mf.read_bytes())==expect
    else:savejson(mf,expect)
    for root,s in c["roots"]:
        d=base/str(root); d.mkdir(exist_ok=True)
        tr,va,_=split(P,s,c["frac"])
        tr,va=tr.to(c["device"]),va.to(c["device"]); ids=design(tr)
        for k in (1,7):fit(d,tr,va,ids,c,root,k,f"founder{k}",0.,found=True)
        for k,name,dose,packet,sha in recipes(d,c,tr.device):
            fit(d,tr,va,ids,c,root,k,name,dose,packet,sha)
    print("All dose-duration training checkpoints saved. Held-out test unopened.",flush=True)

@torch.no_grad()
def replay(base,c,expected=None):
    mf=base/"manifest.json"
    assert json.loads(mf.read_bytes())==json.loads(json.dumps(c))
    hashes={};result=[]
    max_logit=0.
    total=0.
    for root,s in c["roots"]:
        tr,va,te=split(P,s,c["frac"]); ids=design(tr)
        d=base/str(root)
        roster=[(k,f"founder{k}",0.,None,None) for k in (1,7)]+recipes(d,c,"cpu")
        for k,name,dose,packet,sha in roster:
            found=name.startswith("founder")
            for step in [c["founder_steps"]] if found else c["endpoints"]:
                f=path(d,name,step); key=f.relative_to(base).as_posix()
                hashes[key]=digest(f)
                if expected is not None: assert hashes[key]==expected["hashes"][key]
                ck=torch.load(f,map_location="cpu",weights_only=True)
                assert (ck["step"],ck["root"],ck["mode"],ck["name"],ck["dose"],ck["ids"],ck["source"])==(step,root,k,name,dose,ids,sha)
                assert ck["seed"]==(root if found else root+c["child_seed_offset"])
                m=model_from(ck,c["width"],"cpu")
                z=m(tr)
                max_logit=max(max_logit,float((z-ck["logits"]).abs().max()))
                assert torch.allclose(z,ck["logits"],rtol=4e-5,atol=8e-4),key
                if found:
                    assert torch.allclose((z[ids]/T).softmax(-1),ck["packet"],rtol=3e-5,atol=2e-6),key
                elif packet is not None: assert torch.equal(packet,ck["incoming"]),key
                else: assert ck["incoming"] is None,key
                total+=ck["seconds"]
                for j in (1,7) if k==0 else (k,):
                    dv=stats(m,va,j)
                    assert dv["correct"]==ck["dev"][str(j)]["correct"],key
                    assert abs(dv["spectral"]-ck["dev"][str(j)]["spectral"])<2e-4,key
                    assert abs(dv["causal"]-ck["dev"][str(j)]["causal"])<2e-4,key
                    if expected is not None:
                        arm="founder" if found else name.split("_")[-1]
                        result.append(dict(root=root,mode=j,arm=arm,step=step,sha=hashes[key],
                                           train=stats(m,tr,j),dev=dv,test=stats(m,te,j)))
    assert len(hashes)==len(c["roots"])*(2+5*len(c["endpoints"]))
    return dict(manifest_hash=digest(mf),hashes=hashes,max_cpu_gpu_logit=max_logit,active_seconds=total),result

def summarize(base,rows):
    g=defaultdict(list)
    for r in rows:
        g[f'{r["arm"]}_{r["step"]}'].append(r)
    fields=("acc","phase_exact","phase_mae","margin","harmonic_margin","residual_margin","spectral","causal")
    def means(v): return {m:float(np.mean([z["test"][m] for z in v])) for m in fields}
    cells={a:dict(means(v),train_acc=float(np.mean([z["train"]["acc"] for z in v])),
                  n=len(v),marker_pass=sum(z["test"]["markers"] for z in v),joint_pass=sum(z["test"]["joint"] for z in v))
           for a,v in g.items()}
    rng=np.random.default_rng(403129)
    roots=sorted({r["root"] for r in rows})
    ids=rng.integers(len(roots),size=(20000,len(roots)))
    out={}
    for key,terms in {
        **{f"{a}_duration":[(1,f"{a}_9000"),(-1,f"{a}_2700")] for a in DOSES},
        **{f"{a}_minus_none_{s}":[(1,f"{a}_{s}"),(-1,f"none_{s}")] for s in (2700,9000) for a in ("light","heavy")},
        **{f"{a}_duration_interaction":[(1,f"{a}_9000"),(-1,f"{a}_2700"),(-1,"none_9000"),(1,"none_2700")] for a in ("light","heavy")}
    }.items():
        values=np.array([[sum(s*means([r for r in g[gk] if r["root"]==root])[m] for s,gk in terms)
                          for m in fields] for root in roots])
        lo,hi=np.quantile(values[ids].mean(1),[.025,.975],axis=0)
        out[key]={m:dict(mean=float(values[:,i].mean()),lo=float(lo[i]),hi=float(hi[i]),roots=values[:,i].tolist())
                  for i,m in enumerate(fields)}
    savejson(base/"analysis.json",dict(cells=cells,comparisons=out,roots=roots))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("train","audit","score","smoke"))
    a=p.parse_args();torch.set_num_threads(2)
    d=ROOT;c=CFG
    if a.stage=="smoke":
        d=ROOT.with_name("p31_dose_duration_smoke")
        c=dict(CFG,roots=SEEDS[:1],width=16,device="cpu",endpoints=[2,3,4],founder_steps=3)
    if a.stage in ("train","smoke"): train(d,c)
    if a.stage in ("audit","smoke"):
        audit,_=replay(d,c);savejson(d/"audit.json",audit)
        print(f'Audited {len(audit["hashes"])} checkpoints, held-out unopened.')
    if a.stage=="score":
        assert not (d/"heldout.json").exists()
        audit=json.loads((d/"audit.json").read_bytes())
        assert audit["manifest_hash"]==digest(d/"manifest.json")
        # Verify all hashes before scoring any held-out examples.
        assert all(digest(d/k)==v for k,v in audit["hashes"].items())
        audit2,rows=replay(d,c,audit)
        assert audit2==audit
        savejson(d/"heldout.json",dict(audit_sha256=digest(d/"audit.json"),rows=rows))
        summarize(d,rows)
        print(f"Scored {len(rows)} matched records including shared zero-dose controls.")
if __name__=="__main__": main()
