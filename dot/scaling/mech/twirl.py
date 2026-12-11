"""Causal output residual sweep and label-free group twirling at G10."""
from pathlib import Path
import sys,json,math
import numpy as np
import torch
from audit import prof,logits,score,P,SEEDS,split,atomic
D=Path(__file__).resolve().parent
KS=(1,8,32,128,512,2048)
LAM=(1.,.3,.1,.03,.01,.003,.001,0.)

@torch.no_grad()
def run(p,dev):
    d=torch.load(D/'checkpoints'/f'lineage_{p}_00010.pt',map_location=dev,weights_only=True)
    idx=[i for i,(s,a) in enumerate(d['labels']) if a.startswith(('live','shuffle'))]
    labels=[d['labels'][i] for i in idx]
    E,U=d['E'][idx],d['U'][idx]
    ds={s:split(p,s,dev) for s in SEEDS}
    xy=torch.stack([ds[s][1][:64] for s,a in labels])
    y=xy.sum(-1)%p
    n,b=y.shape
    co,profile,*_=prof(E,U)
    rr=(y[...,None]-torch.arange(p,device=dev))%p
    direct=logits(xy,E,U)
    exact=profile.float()[:,None,:].expand(n,b,p).gather(-1,rr)
    def summary(z):return score(z,y,p).mean(1).cpu().tolist()
    lt={str(c):summary(exact+c*(direct-exact)) for c in LAM}
    res=torch.zeros_like(direct)
    xvals=[]
    prev=0
    perm=np.random.default_rng(443081+p*19).permutation(p*p)
    c=torch.arange(p,device=dev)
    for K in KS:
        nshift=min(K,p*p)
        for k in range(prev,nshift,32):
            s=torch.as_tensor(perm[k:min(k+32,nshift)],device=dev)
            sa,sb=s//p,s%p
            sh=torch.stack((sa,sb),-1)[None,:,None,:]
            x=((xy[:,None]+sh)%p).reshape(n,-1,2)
            z=logits(x,E,U).reshape(n,-1,b,p)
            # Undo the shift applied to the input coordinates; no target y is read by this estimator.
            ix=((sa+sb)[:,None]+c[None,:])%p
            ans=z.gather(-1,ix[None,:,None,:].expand_as(z)).sum(1)
            res+=ans
        fit=res/nshift
        xvals.append(dict(K=K,distinct_shifts=nshift,metrics=summary(fit),
                          projection_rmse=((fit-exact)-(fit-exact).mean(-1,keepdim=True)).square().mean((-1,-2)).sqrt().cpu().tolist()))
        prev=nshift
    atomic(D/f'twirl_{p}.json',dict(p=p,labels=labels,baseline=summary(direct),known_exact=summary(exact),
           lambda_residual=lt,monte_carlo=xvals,n_test=b,
           dims=['accuracy','ce','top5','mrr','margin','circ_error']))
    print(p,flush=True)

if __name__=='__main__':
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    for p in P:run(p,torch.device('cuda'))

