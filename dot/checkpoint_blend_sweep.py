"""Packet-only interventions on the second workstream. Equal steps and fresh weights."""
import argparse,itertools,json,math
from pathlib import Path
from statistics import mean
import numpy as np
import torch
from run_rsi_v4 import Batched,T,atomic
from run_recipe_rsi import MOD,ARMS,KEYS,measure,optimize,ALIGN,LRS,WDS,LAMBDA,vector_adam
from torch.nn import functional as F
from trace_recipe_mech import packet_metrics

ONE=('live','founder','one_anchor','two_anchor','mix25','confidence_only','wrong_shape_only',
     'spectral60','rival60','permuted60','founder_drop_mode')
CHAIN=('p00','p05','p10','p30','p50','p70','p100')

def edit(l,f,y,k,i,arm,seed):
    p=l.div(T).softmax(-1);q=f.div(T).softmax(-1)
    if arm=='live':return p
    if arm=='founder':return q
    if arm in ('one_anchor','two_anchor'):
        u=p.clone(); jj=[i%5] if arm=='one_anchor' else [i%5,(i+2)%5]
        u[jj]=q[jj];return u
    if arm=='mix25':return .75*p+.25*q
    ans=torch.arange(MOD,device=l.device)[None,:]==y[:,None]
    phase=(y[:,None]-torch.arange(MOD,device=l.device)[None,:]).float()*2*math.pi/MOD
    def unit(m):
        a=(phase*m).cos()
        a=(a-a.masked_fill(ans,0).sum(-1,keepdim=True)/(MOD-1)).masked_fill(ans,0.)
        return a/a.norm(dim=-1,keepdim=True)
    def conditional(z,true_p):
        s=z.masked_fill(ans,-torch.inf).softmax(-1)*(1.-true_p)
        return torch.where(ans,true_p,s)
    true_p=p.masked_fill(~ans,0).sum(-1,keepdim=True)
    ftrue=q.masked_fill(~ans,0).sum(-1,keepdim=True)
    if arm=='confidence_only':return conditional(l/T,ftrue)
    if arm=='wrong_shape_only':return conditional(f/T,true_p)
    u=unit(k);v=unit(8-k)
    if arm=='founder_drop_mode':
        z0=f/T
        # Founder cosine is calibrated to this oscillator; the mass on the right answer is fixed.
        return conditional(z0-(z0*u).sum(-1,keepdim=True)*u,ftrue)
    new=(.6*((f-l)/T*u).sum(-1,keepdim=True)).clamp(min=0,max=8)
    if arm=='permuted60':
        vv=u.clone()
        rng=np.random.default_rng(seed)
        for r in range(len(y)):
            idx=torch.where(~ans[r])[0]
            vv[r,idx]=u[r,idx[torch.tensor(rng.permutation(MOD-1),device=l.device)]]
        v=vv
    if arm=='spectral60':v=u
    assert arm in ('spectral60','rival60','permuted60')
    return conditional(l/T+new*v,true_p)

def proposed(l,f,y,k,arm):
    alpha=int(arm[1:])/100.
    a=l.div(T).softmax(-1); b=f.div(T).softmax(-1)
    return (1.-alpha)*a+alpha*b
def optimize_late(m,rec,packet,late,x,steps,dev):
    y=x.sum(-1)%MOD
    hc=torch.as_tensor([r[2] for r in rec],device=dev)
    ind=torch.arange(len(rec),device=dev)[:,None]
    lr=torch.tensor([LRS[r[0]] for r in rec],device=dev)
    wd=torch.tensor([WDS[r[1]] for r in rec],device=dev)
    ms=[torch.zeros_like(p) for p in m.w];vs=[torch.zeros_like(p) for p in m.w]
    for t in range(1,steps+1):
        z=m(x)
        hard=-z.log_softmax(-1).gather(-1,y.expand(len(rec),-1)[...,None]).squeeze(-1).mean(-1)
        pseudo=z[ind,hc]
        pu=late if t>steps-25 else packet
        soft=-T*T*(pu*F.log_softmax(pseudo/T,dim=-1)).sum(-1).mean(-1)
        m.zero_grad(set_to_none=True); (hard+LAMBDA*soft).sum().backward()
        vector_adam(m,lr,wd,t,ms,vs)

def model_inputs(p,dev):
    d=json.loads((p/'design.json').read_text())
    j=lambda g:json.loads((p/f'g{g:02d}.json').read_text())
    G=d['gens']; last=j(G); hp=j(G-1); founder=j(0)
    xt,xe,xpool=[torch.tensor(d[k],device=dev) for k in ('train','test','pool')]
    trids={tuple(v):i for i,v in enumerate(d['train'])}
    ids=[trids[tuple(v)] for v in d['pool']]
    return d,last,hp,founder,xt,xe,xpool,ids

def run(p,what,dev):
    d,last,hp,fd,tr,te,pool,rank=model_inputs(p,dev)
    reps=range(3) if what=='one' else range(2)
    arms=ONE if what=='one' else CHAIN
    branches=[(i,s,k) for i,(s,k,a) in enumerate(d['labels']) if a=='adaptive']
    prev={}
    out=[]
    outdir=Path('blend_mech')/'checkpoints'/p.name
    outdir.mkdir(parents=True,exist_ok=True)
    original=json.loads((Path('blend_sweep')/f'{p.name}_blend_sweep.json').read_text(encoding='utf8'))['rows']
    original={(r['g'],r['seed'],r['k'],r['rep'],r['arm']):r for r in original}
    retain={}
    torch.set_grad_enabled(True)

    for g in (range(1) if what=='one' else range(10)):
        specs=[]; probs=[]; keys=[]; tr_seeds=[]; metrics=[]; packetix=[]; late=[]
        for j,s,k in branches:
            r=last['recipes'][j]; jj=r[2]; y=pool[jj].sum(-1)%MOD
            f=torch.tensor(fd['teacher_logits'][j//len(ARMS)],device=dev)[jj]
            base=torch.tensor(hp['teacher_logits'][j],device=dev)[jj]
            for rep in reps:
                sd=16938171+1793*s+4789*rep+3889*g+(0 if what=='one' else 7817)
                for arm in arms:
                    l=prev.get((s,k,rep,arm),base)
                    w=proposed(l,f,y,k,arm)
                    late.append(w)
                    packet_w=l.div(T).softmax(-1) if arm.startswith('late_') else w
                    assert torch.isfinite(w).all() and (w>=0).all() and (w.sum(-1)-1).abs().max()<2e-6
                    if arm in ('spectral60','rival60','permuted60','wrong_shape_only'):
                        basep=l.div(T).softmax(-1)[torch.arange(5,device=dev),y]
                        torch.testing.assert_close(w[torch.arange(5,device=dev),y],basep,atol=1e-6,rtol=1e-6)
                    keys.append((s,k,rep,arm));tr_seeds.append(sd)
                    specs.append((r[0],r[1],[rank[h] for h in jj]));probs.append(packet_w)
                    metrics.append(packet_metrics(T*w.clamp_min(1e-10).log(),y,k))
                    packetix.append(jj)
        m=Batched(MOD,tr_seeds,dev,'bilinear')
        optimize(m,tr_seeds,specs,torch.stack(probs),tr,d['steps'],dev)
        signed=torch.tensor([1 if k==1 else -1 for s,k,r,a in keys],device=dev)
        val=measure(m,te,signed)
        trf=m(pool).detach(); rows=[]
        for i,(s,k,r,a) in enumerate(keys):
            prev[(s,k,r,a)]=trf[i,packetix[i]].clone()
            rows.append(dict(g=g+1,seed=s,k=k,rep=r,arm=a,
                             packet=metrics[i],**dict(zip(KEYS,val[i])),
                             next_packet=packet_metrics(prev[(s,k,r,a)],pool[packetix[i]].sum(-1)%MOD,k)))
        errors=[abs(r[k]-original[(r['g'],r['seed'],r['k'],r['rep'],r['arm'])][k])
                for r in rows for k in KEYS]
        replay_error=max(errors)
        if replay_error>2e-5:
            raise RuntimeError(f'metric replay diverged: {g+1}: {replay_error}')
        retain[g+1]=replay_error
        dst=outdir/f'g{g+1:02d}.pt'
        tmp=dst.with_suffix('.tmp')
        torch.save(dict(keys=keys,weight={k:v.detach().cpu() for k,v in m.state_dict().items()},
                    specs=specs,packetix=packetix,incoming=torch.stack(probs).cpu(),
                    outgoing=trf[torch.arange(len(keys),device=dev)[:,None],torch.tensor(packetix,device=dev)].cpu(),
                    train_steps=d['steps'],metrics=rows,max_replay_diff=replay_error),tmp)
        tmp.replace(dst)
        out.extend(rows)
    atomic(outdir/'replay_check.json',dict(stage_max_abs=retain,rows=len(out),source=str(p)))
    print(p.name,'verified reproduction',len(out),max(retain.values()),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--kind',choices=['one','chain'],required=True)
    args=p.parse_args();assert args.kind=='chain';torch.set_num_threads(2);run(args.run,args.kind,torch.device('cuda'))
