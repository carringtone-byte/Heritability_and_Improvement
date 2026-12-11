"""Separate exact/finite twirl contributions from training and never-trained pairs."""
from pathlib import Path
import torch, numpy as np
from audit import P,SEEDS,split,prof,logits,score,atomic
D=Path(__file__).resolve().parent

@torch.no_grad()
def run(p,dev,kind="lineage"):
    t=10 if kind=="lineage" else (4096 if p<499 else 8192)
    d=torch.load(D/'checkpoints'/f'{kind}_{p}_{t:05d}.pt',weights_only=True,map_location=dev)
    ix=[i for i,(_,a) in enumerate(d['labels']) if a.startswith(('live','shuffle'))]
    E,U=d['E'][ix],d['U'][ix];labels=[d['labels'][i] for i in ix]
    n=len(ix)
    ds={s:split(p,s,dev) for s in SEEDS}
    tr=torch.stack([ds[s][0] for s,a in labels]);te=torch.stack([ds[s][1][:64] for s,a in labels])
    marker=torch.zeros((n,p*p),dtype=torch.bool,device=dev)
    marker.scatter_(1,tr[...,0]*p+tr[...,1],True)
    marker.scatter_(1,tr[...,1]*p+tr[...,0],True)
    cc=torch.arange(p,device=dev)
    diag=torch.zeros((n,p),dtype=torch.float64,device=dev)
    y=te.sum(-1)%p
    for xy in tr.split(384,dim=1):
        z=logits(xy,E,U).double()
        z-=z.mean(-1,keepdim=True)
        target=xy.sum(-1)%p
        pr=z.gather(-1,(target[...,None]-cc[None,None,:])%p)
        w=1+(xy[...,0]!=xy[...,1]).float()
        diag+=(w[...,None]*pr).sum(1)
    _,g,*_=prof(E,U)
    N=marker.sum(1)[:,None]
    g_train=diag/N
    g_other=(g*p*p-diag)/(p*p-N)
    ident=float(((g_train*N+g_other*(p*p-N))/p**2-g).abs().max())
    assert ident<1e-12
    # Test finite averaging without any evaluated training-pair outputs.
    ss=np.random.default_rng(443081+p*19).permutation(p*p)[:min(2048,p*p)]
    buffet=torch.zeros((n,len(y[0]),p),device=dev)
    K=torch.zeros((n,len(y[0])),device=dev)
    for k in range(0,len(ss),32):
        s=torch.as_tensor(ss[k:k+32],device=dev)
        sa,sb=s//p,s%p
        xy=(te[:,None]+torch.stack((sa,sb),-1)[None,:,None])%p
        bad=marker.gather(1,(xy[...,0]*p+xy[...,1]).flatten(1)).reshape(n,len(s),len(y[0]))
        z=logits(xy.flatten(1,2),E,U).reshape(n,len(s),len(y[0]),p)
        i=((sa+sb)[:,None]+cc[None,:])%p
        buffet+=(z.gather(-1,i[None,:,None].expand_as(z))*(~bad)[...,None]).sum(1)
        K+=(~bad).sum(1)
    assert (K>0).all()
    ms=score(buffet/K[...,None],y,p).mean(1).cpu().tolist()
    counts=K.mean(1).cpu().tolist()
    def info(a):
        return torch.stack((1+(a[:,:1]<a[:,1:]).sum(-1),a[:,0]-a[:,1:].amax(-1),
                            a[:,0],a.square().mean(1).sqrt()),dim=-1).cpu().tolist()
    atomic(D/(f'exclude_{p}.json' if kind=='lineage' else f'exclude_{kind}_{p}.json'),dict(p=p,labels=labels,train_ordered=N.cpu().flatten().tolist(),
             metrics_exact_train=info(g_train),metrics_exact_never_trained=info(g_other),metrics_exact_all=info(g),
             never_mean_translations=counts,finite_never=ms,identity_diff=ident,
             exact_names=['true_residual_rank','true_residual_margin','true_residual_logit','profile_rms']))
    print(p,flush=True)
if __name__=='__main__':
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    import argparse
    arg=argparse.ArgumentParser();arg.add_argument('--kind',default='lineage',choices=('lineage','duration'));arg.add_argument('--mod',nargs='+',type=int,default=P)
    a=arg.parse_args()
    for p in a.mod:run(p,torch.device('cuda'),a.kind)

