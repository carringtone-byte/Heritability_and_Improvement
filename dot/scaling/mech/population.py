"""Decompose the sharp projected peak into the packet, clean training and never-trained populations."""
from pathlib import Path
import torch, numpy as np
from audit import P,SEEDS,split,prof,logits,atomic
D=Path(__file__).resolve().parent

@torch.no_grad()
def go(p,kind,t,dev):
    d=torch.load(D/'checkpoints'/f'{kind}_{p}_{t:05d}.pt',map_location=dev,weights_only=True)
    labs=d['labels']; ix=[i for i,(_,a) in enumerate(labs) if a.startswith(('live','shuffle','hard'))]
    labels=[labs[i] for i in ix];n=len(ix)
    E,U=d['E'][ix],d['U'][ix]
    ds={s:split(p,s,dev) for s in SEEDS}
    tr=torch.stack([ds[s][0] for s,a in labels])
    pack=torch.stack([ds[s][2] for s,a in labels])
    cc=torch.arange(p,device=dev)
    def agg(x):
        S=torch.zeros((n,p),dtype=torch.float64,device=dev)
        N=torch.zeros((n,1),dtype=torch.long,device=dev)
        for a in x.split(384,dim=1):
            z=logits(a,E,U).double()
            z-=z.mean(-1,keepdim=True)
            target=a.sum(-1)%p
            pr=z.gather(-1,(target[...,None]-cc[None,None,:])%p)
            w=1+(a[...,0]!=a[...,1]).long()
            S+=(w[...,None]*pr).sum(1);N+=w.sum(1)[:,None]
        return S,N
    trS,trN=agg(tr)
    pcS,pcN=agg(pack)
    _,g,*_=prof(E,U)
    ours={'all':g,'train':trS/trN,'packet':pcS/pcN,
          'except_packet':(p*p*g-pcS)/(p*p-pcN),
          'train_without_packet':(trS-pcS)/(trN-pcN),
          'never_train':(p*p*g-trS)/(p*p-trN)}
    def info(z,k):
        m=1+(z[:,1:]>z[:,:1]).sum(1)
        margin=z[:,0]-z[:,1:].amax(1)
        f=torch.fft.fft(z,dim=-1)/p
        oo=torch.arange(len(z),device=dev)
        cos=2*f[oo,k].real
        return torch.stack([m,margin,cos,z[:,0]],1).cpu().tolist()
    k=torch.tensor([int(a[-1]) if a[-1] in '17' else 1 for s,a in labels],device=dev)
    atomic(D/f'population_{kind}_{p}.json',dict(labels=labels,step=t,
        metrics={a:info(z,k) for a,z in ours.items()},profiles={a:z.cpu().tolist() for a,z in ours.items()},
        names=['rank','margin','k_cosine_amplitude','zero_logit']))
    print(p,kind,flush=True)
if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser();a.add_argument('kind',choices=('lineage','duration','extend'))
    a.add_argument('--mod',nargs='+',type=int,default=P)
    arg=a.parse_args()
    torch.set_num_threads(2); torch.backends.cuda.matmul.allow_tf32=False
    for p in arg.mod:
        t=(10 if arg.kind=='lineage' else (4096 if p<499 else (8192 if arg.kind=='duration' else 32768)))
        go(p,arg.kind,t,torch.device('cuda'))

