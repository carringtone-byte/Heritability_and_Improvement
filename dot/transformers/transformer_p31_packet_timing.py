"""Matched packet timing with equal exposure controls; mod 31 only."""
import argparse
from collections import defaultdict
import csv
import json
import time
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
import torch
from torch.nn import functional as F
from transformer_p31_dose_duration import CFG, P, T, D, design, fit, path, stats, split, label
from transformer_e1 import shuffle, savept, savejson
from transformer_e2_candidate import digest, model_from

ROOT=D/"transformer_runs"/"p31_packet_timing"
C=dict(CFG,roots=((985031,986031),(985043,986043),(985057,986057),(985061,986061),(985073,986073)),
       endpoints=[5400,9000], early_end=3600, dose=.05, shuffle_offset=773521)
ARMS=("none","early","continuous","late","late_shuffle")
MODES=(1,7)

def load(f,dev="cpu"):
    return torch.load(f,map_location=dev,weights_only=True)

def plan(d,root,k,c,tr,ids):
    early=c["early_end"]
    warm,end=c["endpoints"]
    assert end-warm==early
    founder=path(d,f"founder{k}",c["founder_steps"])
    live=load(founder,tr.device)["packet"]
    y=label(tr[ids],P)
    h=shuffle(live,y,root+c["shuffle_offset"]+k)
    ii=torch.arange(len(y),device=y.device)
    assert not torch.equal(h,live) and torch.equal(live[ii,y],h[ii,y])
    assert torch.equal(live.sort(-1).values,h.sort(-1).values)
    prefix=path(d,f"k{k}_prefix",early)
    no=path(d,"none",warm)
    return [(f"k{k}_prefix","prefix",early,None,live,True,founder),
            (f"k{k}_early","early",end,prefix,live,False,founder),
            (f"k{k}_continuous","continuous",end,prefix,live,True,founder),
            (f"k{k}_late","late",end,no,live,True,founder),
            (f"k{k}_late_shuffle","late_shuffle",end,no,h,True,founder)]

def expected(d,k,root,ids,c,row):
    name,arm,stop,start,packet,on,source=row
    return dict(name=name,arm=arm,root=root,seed=root+c["child_seed_offset"],mode=k,step=stop,
                ids=ids,segment_dose=c["dose"] if on else 0.,source_sha=digest(source),
                start_sha=None if start is None else digest(start),start_step=0 if start is None else int(start.stem.split("_")[-1]))

def branch(d,k,root,tr,va,ids,c,row):
    name,arm,stop,start,packet,on,_=row
    f=path(d,name,stop)
    meta=expected(d,k,root,ids,c,row)
    if f.exists():
        old=load(f)
        assert old["meta"]==meta and torch.equal(old["incoming"],packet.cpu())
        return
    torch.manual_seed(meta["seed"])
    from transformer_calibration import ArithmeticTransformer
    m=ArithmeticTransformer(P,c["width"],4,"relu").to(tr.device)
    opt=torch.optim.AdamW(m.parameters(),lr=c["lr"],weight_decay=c["wd"],fused=tr.is_cuda)
    if start:
        prev=load(start,tr.device)
        m.load_state_dict(prev["model"])
        opt.load_state_dict(prev["optimizer"])
    t=time.monotonic()
    y=label(tr,P)
    for step in range(meta["start_step"]+1,stop+1):
        opt.zero_grad(set_to_none=True)
        z=m(tr)
        loss=F.cross_entropy(z,y)
        if on: loss=loss-c["dose"]*T*T*(packet*(z[ids]/T).log_softmax(-1)).sum(-1).mean()
        loss.backward();opt.step()
    with torch.no_grad():
        ck=dict(meta=meta,model=m.state_dict(),optimizer=opt.state_dict(),incoming=packet.cpu(),
                logits=m(tr).cpu(),dev={str(k):stats(m,va,k)},seconds=time.monotonic()-t)
        savept(f,ck)
    print(root,name,stop,round(ck["seconds"],2),round(ck["dev"][str(k)]["acc"],4),flush=True)

def train(base,c):
    base.mkdir(exist_ok=True)
    f=base/"manifest.json"
    assert not (base/"heldout.json").exists() and not (base/"audit.json").exists()
    frozen=json.loads(json.dumps(c))
    if f.exists(): assert json.loads(f.read_bytes())==frozen
    else: savejson(f,frozen)
    for root,sp in c["roots"]:
        d=base/str(root);d.mkdir(exist_ok=True)
        tr,va,_=split(P,sp,c["frac"])
        tr,va=tr.to(c["device"]),va.to(c["device"])
        ids=design(tr)
        for k in MODES: fit(d,tr,va,ids,c,root,k,f"founder{k}",0.,found=True)
        fit(d,tr,va,ids,c,root,0,"none",0.)
        for k in MODES:
            for row in plan(d,root,k,c,tr,ids): branch(d,k,root,tr,va,ids,c,row)
    print("Packet timing training complete; test unopened.",flush=True)

@torch.no_grad()
def audit_or_score(base,c,audit=None):
    mf=base/"manifest.json"
    assert json.loads(mf.read_bytes())==json.loads(json.dumps(c))
    hashes={}; rows=[]; mx=0.; seconds=0.
    if audit:
        assert all(digest(base/p)==h for p,h in audit["hashes"].items())
    for root,sp in c["roots"]:
        d=base/str(root)
        tr,va,te=split(P,sp,c["frac"])
        ids=design(tr)
        old=[(k,f"founder{k}",c["founder_steps"],"founder") for k in MODES]+[(0,"none",i,"none" if i==c["endpoints"][-1] else "warm") for i in c["endpoints"]]
        check=[]
        for k,name,step,arm in old:
            f=path(d,name,step)
            ck=load(f)
            assert (ck["step"],ck["root"],ck["mode"],ck["name"],ck["ids"],ck["dose"])==(step,root,k,name,ids,0.)
            assert ck["incoming"] is None
            check.append((k,arm,f,ck))
        for k in MODES:
            for row in plan(d,root,k,c,tr,ids):
                name,arm,step,_,packet,_,_=row
                f=path(d,name,step); ck=load(f)
                assert ck["meta"]==expected(d,k,root,ids,c,row)
                assert torch.equal(ck["incoming"],packet)
                check.append((k,arm,f,ck))
        for k,arm,f,ck in check:
            key=f.relative_to(base).as_posix()
            hashes[key]=digest(f);seconds+=ck["seconds"]
            m=model_from(ck,c["width"],"cpu")
            z=m(tr)
            mx=max(mx,float((z-ck["logits"]).abs().max()))
            assert torch.allclose(z,ck["logits"],atol=8e-4,rtol=4e-5),key
            if arm=="founder":
                assert torch.allclose((z[ids]/T).softmax(-1),ck["packet"],atol=2e-6,rtol=3e-5),key
            for j in MODES if k==0 else (k,):
                dv=stats(m,va,j); stored=ck["dev"][str(j)]
                assert dv["correct"]==stored["correct"],key
                for metric in ("spectral","causal"):assert abs(dv[metric]-stored[metric])<3e-4,key
                if audit:
                    rows.append(dict(root=root,mode=j,arm=arm,path=key,sha=hashes[key],dev=dv,test=stats(m,te,j),train=stats(m,tr,j)))
    assert len(hashes)==14*len(c["roots"])
    before=dict(manifest_sha=digest(mf),hashes=hashes,max_logit_err=mx,active_seconds=seconds)
    if audit: assert before==audit
    return before,rows

def summarize(d,rows):
    g=defaultdict(list)
    for r in rows:g[r["arm"]].append(r)
    fields=("acc","spectral","causal","phase_mae","phase_exact","margin","harmonic_margin","residual_margin")
    means={arm:dict(**{k:float(np.mean([r["test"][k] for r in rr])) for k in fields},
                    acc_pass=sum(r["test"]["acc"]>=.90 for r in rr),
                    marker_pass=sum(r["test"]["markers"] for r in rr),joint=sum(r["test"]["joint"] for r in rr),n=len(rr))
           for arm,rr in g.items()}
    roots=sorted({r["root"] for r in rows})
    n=len(roots); inds=np.random.default_rng(199911).integers(n,size=(20000,n))
    paired={}
    for a,b in (("late","early"),("late","continuous"),("late","late_shuffle"),("late","none"),("late","warm"),("early","none"),("continuous","none")):
        arr=np.array([[np.mean([r["test"][k] for r in g[a] if r["root"]==root])-np.mean([r["test"][k] for r in g[b] if r["root"]==root]) for k in fields] for root in roots])
        bs=arr[inds].mean(1)
        paired[f"{a}_minus_{b}"]={k:dict(delta=float(arr[:,i].mean()),interval=np.quantile(bs[:,i],[.025,.975]).tolist(),root_values=arr[:,i].tolist()) for i,k in enumerate(fields)}
    savejson(d/"analysis.json",dict(roots=roots,means=means,paired=paired))
    return means,paired

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=("train","audit","score","smoke"))
    a=ap.parse_args();torch.set_num_threads(2)
    d,c=ROOT,C
    if a.stage=="smoke":
        d=ROOT.with_name("p31_packet_timing_smoke")
        c=dict(C,roots=C["roots"][:1],device="cpu",width=16,founder_steps=3,endpoints=[3,5],early_end=2)
    if a.stage in ("train","smoke"):train(d,c)
    if a.stage in ("audit","smoke"):
        x,_=audit_or_score(d,c);savejson(d/"audit.json",x)
        print(f'Verified {len(x["hashes"])} weight snapshots; test unopened.',flush=True)
    if a.stage in ("score","smoke"):
        f=d/"heldout.json"
        assert not f.exists()
        x=json.loads((d/"audit.json").read_bytes())
        _,rows=audit_or_score(d,c,x)
        savejson(f,dict(audit_sha=digest(d/"audit.json"),rows=rows))
        m,p=summarize(d,rows)
        print(json.dumps(dict(means=m,late_vs_early=p["late_minus_early"]),indent=2))
if __name__=="__main__":main()
