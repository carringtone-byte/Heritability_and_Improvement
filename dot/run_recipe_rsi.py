"""Bounded teaching-recipe search. Test is scored only after the search."""
import argparse, hashlib, json, math, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from run_rsi_v4 import Batched, fit, atomic, remove, T, LAMBDA

ARMS=('adaptive','local_random','global_random','frozen_search','fixed')
LRS=(.003,.0045,.006,.008,.011,.015,.020)
WDS=(.0005,.0015,.003,.006,.012)
BASE=(2,2)
MOD=31
N_STEPS=100
# The gate is intentionally soft enough to apply at a short compute budget.
ALIGN=.02
IMPROVE_CE=.01

def split(key):
    orbits=np.array([(a,b) for a in range(MOD) for b in range(a,MOD)])
    rr=np.random.default_rng(key); orbits=orbits[rr.permutation(len(orbits))]
    tr,va,te=np.split(orbits,[int(len(orbits)*.72),int(len(orbits)*.86)])
    wide=lambda x:np.concatenate((x,x[x[:,0]!=x[:,1]][:,::-1]))
    index=[{tuple(x) for x in z} for z in (tr,va,te)]
    assert not (index[0]&index[1] or index[0]&index[2] or index[1]&index[2])
    return tr,*map(wide,(tr,va,te))

def distinct_packet(x,order):
    chosen=[]; sums=set()
    for i in order:
        z=int(x[i].sum()%MOD)
        if z not in sums:
            sums.add(z);chosen.append(int(i))
        if len(chosen)==5: return tuple(chosen)
    raise AssertionError('cannot supply distinct sums')

def hash_w(w):
    return [hashlib.sha256(np.ascontiguousarray(u.detach().cpu().numpy()).tobytes()).hexdigest() for u in w]

def vector_adam(m,lr,wd,i,ms,vs):
    with torch.no_grad():
        for p,a,b in zip(m.w,ms,vs):
            shape=(len(lr),)+(1,)*(p.ndim-1)
            grad=p.grad+wd.view(shape)*p
            a.lerp_(grad,.1); b.mul_(.98).addcmul_(grad,grad,value=.02)
            z=(a/(1-.9**i))/((b/(1-.98**i)).sqrt()+1e-8)
            p.add_(-lr.view(shape)*z)

def measure(m,data,mode):
    with torch.no_grad():
        z=m(data); y=data.sum(-1)%MOD
        def met(out):
            ce=-out.log_softmax(-1).gather(-1,y.expand(len(out),-1)[...,None]).squeeze(-1).mean(-1)
            return (out.argmax(-1)==y).float().mean(-1),ce
        acc,ce=met(z)
        comp1,c1=met(m(data,emb=remove(m.w[0],MOD,1)));comp7,c7=met(m(data,emb=remove(m.w[0],MOD,7)))
        norm=z-z.mean(-1,keepdim=True)
        c=(y[:,None]-torch.arange(MOD,device=y.device)[None,:])*(2*math.pi/MOD)
        def amplitude(k):return (norm*(c*k).cos()).mean((1,2))
        score=(amplitude(1)-amplitude(7))*mode
        causal=(c1-c7)*mode
        return torch.stack((acc,ce,score,causal,comp1,comp7),-1).cpu().tolist()

KEYS=('accuracy','ce','phase','causal','acc_without_1','acc_without_7')

def promote(a,b):
    if b[2]<ALIGN or b[3]<ALIGN:return 0
    # Always protect validation accuracy; on exact ties require a meaningful loss reduction.
    return int(b[0]>a[0]+1e-7 or (abs(b[0]-a[0])<=1e-7 and b[1]<a[1]-IMPROVE_CE))

def choose_proposal(src,r,g,key,pairs,current):
    # A bounded fixed controller on the actual parent output for training pairs.
    # No validation/test queries and no direct Fourier mode labels.
    rng=np.random.default_rng(key)
    li,wi,packet=current
    py=(pairs.sum(-1)%MOD)
    rt=np.arange(len(pairs))
    if src is not None:
        truth=src[rt,py]; masked=src.copy();masked[rt,py]=-np.inf
        margin=truth-masked.max(-1)
        correct=margin>0
        if g%2:
            li=int(np.clip(li+(1 if (not correct.all() and correct.mean()<.985) or g<=3 else -1),0,len(LRS)-1))
            if li==current[0]:li=int(np.clip(li-1,0,len(LRS)-1))
        else:
            wi=int(np.clip(wi+(-1 if np.median(margin)<2 else 1),0,len(WDS)-1))
            if wi==current[1]:wi=int(np.clip(wi+(-1 if wi==len(WDS)-1 else 1),0,len(WDS)-1))
        positive=np.where(correct,margin,np.inf)
        # Most uncertain correct responses in rotating random two-thirds of the train pool.
        eligible=rng.choice(len(pairs),int(len(pairs)*.67),replace=False)
        eligible=eligible[np.argsort(positive[eligible],kind='stable')]
        rest=np.argsort(positive,kind='stable')
        chosen=distinct_packet(pairs,np.r_[eligible,rest])
    else:
        if r=='global_random':
            li,wi=int(rng.integers(len(LRS))),int(rng.integers(len(WDS)))
        elif g%2:
            li+= (1 if li==0 else -1 if li==len(LRS)-1 else rng.choice([-1,1]))
        else:
            wi+= (1 if wi==0 else -1 if wi==len(WDS)-1 else rng.choice([-1,1]))
        chosen=distinct_packet(pairs,rng.permutation(len(pairs)))
    return (int(li),int(wi),chosen)

def optimize(m,seeds,rec,packet,x,steps,dev):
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
        soft=-T*T*(packet*F.log_softmax(pseudo/T,dim=-1)).sum(-1).mean(-1)
        m.zero_grad(set_to_none=True); (hard+LAMBDA*soft).sum().backward()
        vector_adam(m,lr,wd,t,ms,vs)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--split',type=int,required=True)
    p.add_argument('--seeds',type=int,nargs='+',required=True)
    p.add_argument('--gens',type=int,default=10);p.add_argument('--steps',type=int,default=N_STEPS)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--device',default='cuda')
    args=p.parse_args(); out=args.out; out.mkdir(parents=True,exist_ok=True)
    d=torch.device(args.device); torch.set_num_threads(3)
    if d.type=='cuda':torch.backends.cuda.matmul.allow_tf32=False
    pool,tr,va,te=split(args.split)
    tx,vx,px=[torch.as_tensor(a,device=d) for a in (tr,va,pool)]
    idx={tuple(x):j for j,x in enumerate(tr.tolist())}
    grow=[idx[tuple(x)] for x in pool.tolist()]
    labels=[(s,k,a) for s in args.seeds for k in (1,7) for a in ARMS];R=len(labels)
    spec=dict(split=args.split,seeds=args.seeds,steps=args.steps,gens=args.gens,labels=labels,
              pool=pool.tolist(),train=tr.tolist(),validation=va.tolist(),test=te.tolist(),
              lr=LRS,wd=WDS,gate=ALIGN,device=args.device,torch=torch.__version__)
    spec=json.loads(json.dumps(spec)); df=out/'design.json'
    if df.exists():assert json.loads(df.read_text())==spec
    else:atomic(df,spec)
    rg=np.random.default_rng(args.split+6)
    init_packet=distinct_packet(pool,rg.permutation(len(pool)))
    gx=torch.as_tensor(pool[list(init_packet)],device=d)
    g0file=out/'g00.json'
    def weights_write(g,weights):
        f=out/f'g{g:02d}'
        tmp=f.with_suffix('.tmppt');torch.save({f'w.{j}':x.detach().cpu() for j,x in enumerate(weights)},tmp)
        tmp.replace(f.with_suffix('.pt'))
    if not g0file.exists():
        cfg=argparse.Namespace(activation='bilinear',lr=.006,wd=.003,optimizer='adam_l2',founder_project=True)
        # Construction has access to train only. Validation is descriptive.
        founders=[k for s in args.seeds for k in (1,7)]
        fm,trace,pk,ih=fit(MOD,[1291+31*s for s in args.seeds for _ in (1,7)],
                          d,tx,vx,gx,1800,found=founders,cfg=cfg)
        weights_write(0,fm.w)
        with torch.no_grad():fl=fm(px).cpu().tolist()
        atomic(g0file,dict(teacher_logits=fl,founder_val=trace[-1]['rows'],initial_hash=ih,packet=init_packet))
    g0=json.loads(g0file.read_text())
    founders=np.array(g0['teacher_logits'],dtype=np.float32)
    root=np.repeat(founders,len(ARMS),axis=0)
    for g in range(1,args.gens+1):
        dest=out/f'g{g:02d}.json'
        if dest.exists():continue
        prev=json.loads((out/f'g{g-1:02d}.json').read_text()) if g>1 else None
        parent=root if prev is None else np.array(prev['teacher_logits'],dtype=np.float32)
        incumbent=[(*BASE,tuple(g0['packet'])) for x in labels] if prev is None else [tuple([r[0],r[1],tuple(r[2])]) for r in prev['recipes']]
        rec=[]; packet=[]; bseed=[]
        for j,(s,k,a) in enumerate(labels):
            teach=root[j] if a in ('frozen_search','fixed') else parent[j]
            old=incumbent[j]
            key=args.split+10000*s+2713*g+k*103
            if a=='fixed': prop=old
            else:prop=choose_proposal(teach if a in ('adaptive','frozen_search') else None,a,g,key,pool,old)
            for r in (old,prop):
                rec.append((r[0],r[1],[grow[i] for i in r[2]]));packet.append(teach[list(r[2])])
                bseed.append(270041+1193*g+577*s)
        packet=torch.as_tensor(np.stack(packet),device=d).div(T).softmax(-1)
        m=Batched(MOD,bseed,d,'bilinear')
        initial=hash_w(m.w)
        modes=torch.tensor([1 if k==1 else -1 for _,k,_ in labels for _ in range(2)],device=d)
        optimize(m,bseed,rec,packet,tx,args.steps,d)
        mv=measure(m,vx,modes)
        choices=[promote(*mv[2*j:2*j+2]) if a!='fixed' else 0 for j,(_,_,a) in enumerate(labels)]
        ix=[2*j+c for j,c in enumerate(choices)]
        recipes=[(rec[i][0],rec[i][1],[next(k for k,u in enumerate(grow) if u==q) for q in rec[i][2]]) for i in ix]
        weights_write(g,[x[ix].detach() for x in m.w])
        with torch.no_grad():export=m(px)[ix].cpu().tolist()
        atomic(dest,dict(g=g,initial_hash=initial,recipes=recipes,choices=choices,validation_cand=mv,
                         candidate_train_indices=rec,teacher_logits=export,steps=args.steps,elapsed_unix=time.time()))
        print(g,{a:round(np.mean([mv[i][0] for i,l in zip(ix,labels) if l[-1]==a]),3) for a in ARMS},flush=True)

if __name__=='__main__':main()
