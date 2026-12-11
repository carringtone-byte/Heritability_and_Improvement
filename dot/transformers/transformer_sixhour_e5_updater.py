"""Common-start updater assay; held-out evaluation cannot alter policy or feedback."""
import argparse
import json

import numpy as np
import torch
from torch import nn

from transformer_e1 import savejson, savept
from transformer_e2_candidate import digest
from transformer_sixhour_e5_bank import GRID, N, ROOT, bank

EPOCHS=10
PROBES=3
ARMS=("start","frozen_g0","learned_g10","shuffled_g10")
METRICS=("accuracy","spectral","causal","retention","utility")


def quantities(row, key):
    q=row[key]
    sign=1 if row["mode"]==1 else -1
    spec, causal=sign*q["spectral"],sign*q["causal"]
    keep=float(min(spec,causal)>=.02)
    return np.array([q["accuracy"],spec,causal,keep,.8*q["accuracy"]+.2*keep])


def contexts(rows, group, rep, key):
    out={}
    for r in rows:
        if r["group"]!=group or r["replica"]!=rep:
            continue
        k=(r["root"],r["mode"])
        out.setdefault(k,np.full((N,len(METRICS)),np.nan))[r["recipe"]]=quantities(r,key)
    assert all(np.isfinite(a).all() for a in out.values())
    return out


def episodes(support, objective=None, count=32, seed=1):
    rng=np.random.default_rng(seed)
    result=[]
    for context,q in sorted(support.items()):
        r=None if objective is None else objective[context][:,-1]
        for _ in range(count):
            start=rng.normal(0.,.65,N)
            prob=np.exp(start-start.max())
            prob/=prob.sum()
            observed=rng.choice(N,size=PROBES,replace=False,p=prob)
            values=q[observed,-1]
            feedback=np.zeros(N)
            feedback[observed]=values-values.mean()
            shuffled=np.zeros(N)
            shuffled[observed]=(values-values.mean())[rng.permutation(PROBES)]
            result.append((context,start,observed,feedback,shuffled,r))
    return result


def kernel():
    # Warm start transfers utility differences to recipes sharing design factors.
    x=np.array(GRID)
    n=(x[:,None,:]==x[None,:,:]).sum(-1)
    return torch.tensor(2.0*(.5**(3-n)),dtype=torch.float64)


def tensor_rows(rows,i):
    return torch.from_numpy(np.stack([v[i] for v in rows]))


def fit(folder, data):
    support=contexts(data["rows"],"train",0,"dev")
    objective=contexts(data["rows"],"train",1,"dev")
    if len(support)<4:
        raise ValueError("fewer than two completed paired blocks")
    eps=episodes(support,objective,count=64,seed=411271)
    start,x,y=[tensor_rows(eps,i) for i in (1,3,5)]
    initial=kernel()
    update=nn.Parameter(initial.clone())
    opt=torch.optim.Adam([update],lr=.035)
    for epoch in range(EPOCHS+1):
        if epoch:
            for _ in range(8):
                opt.zero_grad()
                u=((start+x@update.T).softmax(-1)*y).sum(-1).mean()
                (-u+.002*(update-initial).square().mean()).backward()
                opt.step()
        savept(folder/f"updater_g{epoch:02d}.pt",dict(kernel=update.detach().clone(),epoch=epoch))
    return initial,update.detach().clone()


def policy(folder):
    d=folder/"bank_dev.json"
    payload=json.loads(d.read_bytes())
    early,late=fit(folder,payload)
    support=contexts(payload["rows"],"assessment",0,"dev")
    eps=episodes(support,count=64,seed=551081)
    l,x,y=[tensor_rows(eps,i) for i in (1,3,4)]
    probs=torch.stack([v.softmax(-1) for v in (l,l+x@early.T,l+x@late.T,l+y@late.T)],1)
    entries=[]
    for ep,p in zip(eps,probs.tolist()):
        key,_,observed,_,_,_=ep
        entries.append(dict(root=key[0],mode=key[1],observed=observed.tolist(),weights=p))
    savejson(folder/"locked_policy.json",dict(
        bank_sha256=digest(d), probes=PROBES, arms=ARMS, episodes=entries,
        updaters={f"updater_g{g:02d}.pt":digest(folder/f"updater_g{g:02d}.pt") for g in range(EPOCHS+1)}))


def summarize(folder, outcome, locked):
    grouped={}
    for ep in locked["episodes"]:
        k=(ep["root"],ep["mode"])
        q=np.asarray(ep["weights"])
        assert q.shape==(len(ARMS),N) and np.allclose(q.sum(-1),1)
        grouped.setdefault(k,[]).append(q @ outcome[k])
    root_results={}
    for root in sorted({k[0] for k in grouped}):
        root_results[root]=np.mean([np.mean(grouped[root,k],axis=0) for k in (1,7)],axis=0)
    x=np.array(list(root_results.values()))
    delta=x[:,2]-x[:,1]
    rng=np.random.default_rng(817713)
    ids=rng.integers(len(x),size=(12000,len(x)))
    interval=np.quantile(delta[ids].mean(1),[.025,.975],axis=0)
    savejson(folder/"analysis.json",dict(
        metrics=METRICS, arms=ARMS, roots=list(root_results),
        mean=x.mean(0).tolist(), root_values=x.tolist(),
        g10_minus_g0=delta.mean(0).tolist(), exploratory_bootstrap=interval.tolist(),
        root_differences=delta.tolist()))


def score(folder):
    assert not (folder/"heldout.json").exists()
    lp=folder/"locked_policy.json"
    locked=json.loads(lp.read_bytes())
    d=folder/"bank_dev.json"
    frozen=json.loads(d.read_bytes())
    assert locked["bank_sha256"]==digest(d)
    for name,h in locked["updaters"].items():
        assert digest(folder/name)==h
    # Hashes must pass before opening test.
    for rel,h in frozen["hashes"].items():
        assert digest(folder/rel)==h
    payload=bank(folder,open_test=True)
    assert payload["hashes"]==frozen["hashes"]
    outcome=contexts(payload["rows"],"assessment",1,"test")
    result=dict(locked_policy_sha256=digest(lp), scores=[
        {k:v for k,v in r.items() if k!="dev"} for r in payload["rows"] if "test" in r])
    savejson(folder/"heldout.json",result)
    summarize(folder,outcome,locked)
    print("E5 held-out scored from frozen policies",flush=True)


def smoke():
    rng=np.random.default_rng(1)
    dest=ROOT.with_name("e5_updater_synthetic_smoke")
    dest.mkdir(exist_ok=True)
    sampled=[]
    for g in ("train","assessment"):
        for w in range(4):
            for k in (1,7):
                for r in (0,1):
                    for a in range(N):
                        q=dict(accuracy=float(rng.random()),spectral=.03,causal=.04)
                        sampled.append(dict(root=w,mode=k,group=g,replica=r,recipe=a,dev=q))
    savejson(dest/"bank_dev.json",dict(rows=sampled))
    policy(dest)
    locked=json.loads((dest/"locked_policy.json").read_bytes())
    outcomes=contexts(sampled,"assessment",1,"dev")
    assert len(locked["episodes"])==4*2*64
    assert all(len(set(e["observed"]))==PROBES for e in locked["episodes"])
    summarize(dest,outcomes,locked)
    print("E5 updater synthetic smoke passed; no empirical outcome scored",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("policy","score","smoke"))
    args=p.parse_args()
    torch.set_num_threads(2)
    if args.stage=="smoke":
        smoke()
    elif args.stage=="policy":
        if (ROOT/"locked_policy.json").exists() or (ROOT/"heldout.json").exists():
            raise ValueError("policy already frozen")
        policy(ROOT)
    else:
        score(ROOT)
