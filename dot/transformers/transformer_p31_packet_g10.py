"""Frozen p31 G0 -> G10 test; training never scores held-out data."""
import argparse
from shutil import copyfile
from collections import defaultdict
import json
import numpy as np
import torch
from transformer_p31_packet_timing import C, MODES, load, branch, expected
from transformer_p31_dose_duration import D,P,T,design,fit,path,stats,split,label
from transformer_e1 import shuffle,savejson
from transformer_e2_candidate import digest,model_from

ROOT=D/"transformer_runs"/"p31_packet_g10"
CFG=dict(C, roots=((991021,992021),(991027,992027),(991031,992031),(991039,992039),(991051,992051)),
         generations=10, stride=100001, endpoints=[3600,9000])
ARMS=("early_live","continuous_live","early_replay","early_shuffle")
FIELDS=("acc","spectral","causal","phase_mae","phase_exact","margin","harmonic_margin","residual_margin","markers","joint")

def read(f):
    return json.loads(f.read_bytes())

def roster(d,c,root,tr,ids):
    """Yield in dependency order. Source packet always computed from final logits."""
    y=label(tr[ids],P)
    first,end=c["endpoints"]
    assert first==c["early_end"]
    for g in range(1,c["generations"]+1):
        cg=dict(c,child_seed_offset=c["child_seed_offset"]+c["stride"]*(g-1))
        for k in MODES:
            founder=path(d,f"founder{k}",c["founder_steps"])
            for arm in ARMS:
                key=f"g{g:02d}_k{k}_{arm}"
                source=founder if g==1 or arm=="early_replay" else path(d,f"g{g-1:02d}_k{k}_{arm}",end)
                cf=load(source)
                packet=cf["packet"] if source==founder else (cf["logits"][ids]/T).softmax(-1)
                if arm=="early_shuffle":
                    qq=shuffle(packet,y.cpu(),root+c["shuffle_offset"]+k+g*c["stride"])
                    ii=torch.arange(len(y))
                    assert torch.equal(qq[ii,y.cpu()],packet[ii,y.cpu()])
                    assert torch.equal(qq.sort(-1).values,packet.sort(-1).values)
                    assert not torch.equal(qq,packet)
                    packet=qq
                packet=packet.to(tr.device)
                # G1 three unshuffled arms share prefix; early live/replay share endpoint.
                prefix_key=f"g01_k{k}_early_live_p" if g==1 and arm!="early_shuffle" else key+"_p"
                prefix=path(d,prefix_key,first)
                if g!=1 or arm in ("early_live","early_shuffle"):
                    yield g,k,arm,cg,(prefix_key,"prefix",first,None,packet,True,source)
                yield g,k,arm,cg,(key,arm,end,prefix,packet,arm=="continuous_live",source)

def scan(base,c,stage,audit=None):
    if stage=="train":
        base.mkdir(exist_ok=True)
        assert not (base/"audit.json").exists() and not (base/"heldout.json").exists()
    mf=base/"manifest.json"
    frozen=json.loads(json.dumps(c))
    if mf.exists(): assert read(mf)==frozen
    else:
        assert stage=="train"
        savejson(mf,frozen)
    hashes={}; maxerr=0.; secs=0.; rows=[]
    if audit: assert digest(mf)==audit["manifest_sha"]
    def check(f,ck,root,k,g,arm,tr,va,te,ids,emitted=True):
        nonlocal maxerr,secs
        rel=f.relative_to(base).as_posix()
        sha=digest(f); hashes[rel]=sha
        if audit: assert audit["hashes"][rel]==sha
        with torch.no_grad():
            m=model_from(ck,c["width"],"cpu")
            zz=m(tr)
            err=float((zz-ck["logits"]).abs().max())
            assert torch.allclose(zz,ck["logits"],atol=8e-4,rtol=4e-5),(rel,err)
            maxerr=max(maxerr,err)
            if g==0: assert torch.allclose((zz[ids]/T).softmax(-1),ck["packet"],atol=2e-6,rtol=3e-5),rel
            dev=stats(m,va,k); old=ck["dev"][str(k)]
            assert dev["correct"]==old["correct"],rel
            for metric in ("spectral","causal"):assert abs(dev[metric]-old[metric])<3e-4,(rel,metric)
            if emitted and stage=="score":
                rows.append(dict(root=root,mode=k,generation=g,arm=arm,path=rel,sha=sha,dev=dev if g==0 else old,test=stats(m,te,k)))
        secs+=ck["seconds"]
    for root,sp in c["roots"]:
        d=base/str(root)
        tr,va,te=split(P,sp,c["frac"])
        if stage=="train":
            d.mkdir(exist_ok=True)
            tr,va=tr.to(c["device"]),va.to(c["device"])
        ids=design(tr)
        for k in MODES:
            f=path(d,f"founder{k}",c["founder_steps"])
            if stage=="train": fit(d,tr,va,ids,c,root,k,f"founder{k}",0.,found=True)
            else:
                ck=load(f)
                assert (ck["step"],ck["root"],ck["mode"],ck["seed"],ck["ids"],ck["incoming"])==(c["founder_steps"],root,k,root,ids,None)
                check(f,ck,root,k,0,"founder",tr,va,te,ids)
        for g,k,arm,cg,row in roster(d,c,root,tr,ids):
            name,which,end,_,pkt,_,_=row
            f=path(d,name,end)
            if stage=="train":
                if g==1 and arm=="early_replay":
                    # Alias identical fit via byte copy. Metadata/provenance validated as early_live below.
                    source=path(d,f"g01_k{k}_early_live",end)
                    if not f.exists():
                        tmp=f.with_suffix(".copytmp");copyfile(source,tmp);tmp.replace(f)
                    assert digest(f)==digest(source)
                else: branch(d,k,root,tr,va,ids,cg,row)
            else:
                ck=load(f)
                erow=(f"g01_k{k}_early_live","early_live",*row[2:]) if g==1 and arm=="early_replay" else row
                assert ck["meta"]==expected(d,k,root,ids,cg,erow),(root,g,k,arm)
                assert torch.equal(ck["incoming"],pkt)
                check(f,ck,root,k,g,arm,tr,va,te,ids,which!="prefix")
                if g==1 and arm=="early_replay":
                    assert digest(f)==digest(path(d,f"g01_k{k}_early_live",end))
                    secs-=ck["seconds"]
        print(root,stage,"complete",flush=True)
    wanted=len(c["roots"])*len(MODES)*(1+6+8*(c["generations"]-1))
    assert len(list(base.glob("*/*.pt")))==wanted
    if stage!="train":
        assert len(hashes)==wanted
        out=dict(manifest_sha=digest(mf),hashes=hashes,max_logit_err=maxerr,active_seconds=secs)
        if audit: assert out==audit
        return out,rows

def summary(base,rows):
    group=defaultdict(list)
    for r in rows:group[(r["generation"],r["arm"])].append(r)
    roots=sorted({r["root"] for r in rows})
    n=len(roots); b=np.random.default_rng(41910).integers(n,size=(20000,n))
    def vals(rr,k):
        return np.array([np.mean([r["test"][k] for r in rr if r["root"]==root]) for root in roots])
    def infer(a):
        return dict(mean=float(a.mean()),interval=np.quantile(a[b].mean(1),[.025,.975]).tolist(),roots=a.tolist())
    means={}; contrasts={}
    for (g,arm),rr in group.items():
        means.setdefault(str(g),{})[arm]=dict(**{k:infer(vals(rr,k)) for k in FIELDS},
          checks=dict(n=len(rr),arithmetic=sum(r["test"]["acc"]>=.9 for r in rr),marker=sum(r["test"]["markers"] for r in rr),joint=sum(r["test"]["joint"] for r in rr)))
    for g in sorted({r["generation"] for r in rows}-{0}):
        for arm in ARMS[1:]:
            a=group[g,"early_live"]; q=group[g,arm]
            contrasts.setdefault(str(g),{})[f"early_live_minus_{arm}"]={k:infer(vals(a,k)-vals(q,k)) for k in FIELDS}
    savejson(base/"analysis.json",dict(roots=roots,means=means,contrasts=contrasts))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=("train","audit","score","summarize","smoke"))
    a=ap.parse_args().stage;torch.set_num_threads(2); c=CFG;base=ROOT
    if a=="smoke":
        c=dict(CFG,roots=CFG["roots"][:1],width=16,founder_steps=3,early_end=2,endpoints=[2,5],generations=3,device="cpu")
        base=ROOT.with_name(ROOT.name+"_smoke")
    if a in ("train","smoke"): scan(base,c,"train")
    if a in ("audit","smoke"):
        assert not (base/"heldout.json").exists()
        out,_=scan(base,c,"audit");savejson(base/"audit.json",out)
        print("Audited",len(out["hashes"]),"weight paths; test unopened.",flush=True)
    if a in ("score","smoke"):
        f=base/"heldout.json"; assert not f.exists()
        out,rows=scan(base,c,"score",read(base/"audit.json"))
        assert len(rows)==len(c["roots"])*len(MODES)*(1+c["generations"]*len(ARMS))
        savejson(f,dict(audit_sha=digest(base/"audit.json"),rows=rows))
    if a in ("score","smoke","summarize"):
        summary(base,read(base/"heldout.json")["rows"])
if __name__=="__main__":main()

