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
CHAIN=('live','blend05','blend10','floor165','floor190','floor225','late_floor225','late_rival225','founder')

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
    if arm in ('live','founder'):return edit(l,f,y,k,0,arm,0)
    p=l.div(T).softmax(-1);q=f.div(T).softmax(-1)
    if arm.startswith('blend'):
        alpha=(.05 if arm=='blend05' else .10)
        return (1-alpha)*p+alpha*q
    aim=float(arm[-3:])/100.
    a=(y[:,None]-torch.arange(MOD,device=l.device)[None,:])*2*math.pi/MOD
    current=2*(l*a.mul(k).cos()).mean(-1,keepdim=True)
    gap=(aim-current).clamp(min=0,max=aim)
    n=k if 'rival' not in arm else 8-k
    ans=torch.arange(MOD,device=l.device)[None,:]==y[:,None]
    truth=p.masked_fill(~ans,0.).sum(-1,keepdim=True)
    z=(l+gap*(a*n).cos()).div(T).masked_fill(ans,-torch.inf).softmax(-1)*(1.-truth)
    return torch.where(ans,truth,z)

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
    for g in (range(1) if what=='one' else range(10)):
        specs=[]; probs=[]; keys=[]; tr_seeds=[]; metrics=[]; packetix=[]; late=[]
        for j,s,k in branches:
            r=last['recipes'][j]; jj=r[2]; y=pool[jj].sum(-1)%MOD
            f=torch.tensor(fd['teacher_logits'][j//len(ARMS)],device=dev)[jj]
            base=torch.tensor(hp['teacher_logits'][j],device=dev)[jj]
            for rep in reps:
                sd=8471563+1793*s+4789*rep+3889*g+(0 if what=='one' else 7817)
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
        optimize_late(m,specs,torch.stack(probs),torch.stack(late),tr,d['steps'],dev)
        signed=torch.tensor([1 if k==1 else -1 for s,k,r,a in keys],device=dev)
        val=measure(m,te,signed)
        trf=m(pool).detach(); rows=[]
        for i,(s,k,r,a) in enumerate(keys):
            prev[(s,k,r,a)]=trf[i,packetix[i]].clone()
            rows.append(dict(g=g+1,seed=s,k=k,rep=r,arm=a,
                             packet=metrics[i],**dict(zip(KEYS,val[i])),
                             next_packet=packet_metrics(prev[(s,k,r,a)],pool[packetix[i]].sum(-1)%MOD,k)))
        out.extend(rows)
    root=Path('mech');root.mkdir(exist_ok=True)
    arm_summ={}
    for g in sorted({r['g'] for r in out}):
        arm_summ[g]={}
        for a in arms:
            arm_summ[g][a]={}
            for k in (1,7):
                rs=[r for r in out if r['g']==g and r['arm']==a and r['k']==k]
                arm_summ[g][a][k]={x:mean(r[x] for r in rs) for x in ('accuracy','phase','causal')} | {
                   'gate':mean(r['phase']>=ALIGN and r['causal']>=ALIGN for r in rs),
                   'packet_mode_amp':mean(r['packet']['cos'] for r in rs)}
    atomic(root/f'{p.name}_{what}_light.json',dict(rows=out,summary=arm_summ))
    print(p.name,what,json.dumps(arm_summ[max(arm_summ)]),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--kind',choices=['one','chain'],required=True)
    args=p.parse_args();assert args.kind=='chain';torch.set_num_threads(2);run(args.run,args.kind,torch.device('cuda'))
