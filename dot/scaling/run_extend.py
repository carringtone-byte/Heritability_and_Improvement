"""Non-retuned compute extension at the largest nested tier; checks overlap with the locked data panel."""
import argparse, time
import numpy as np
import torch
import torch.nn.functional as F
from run_scale import P,SEEDS,B,LR,M,seed,split,save,OUT

C=(128,256,512,1024,2048,4096,8192,16384,32768)
@torch.no_grad()
def diagnostic(m,te,p):
    z=torch.zeros((len(m.E),5),device=te.device)
    for x in te.split(256,1):
        y=x.sum(-1)%p
        q=m(x)
        z[:,0]+=(q.argmax(-1)==y).sum(-1)
        z[:,1]+=F.cross_entropy(q.transpose(1,2),y,reduction='none').sum(-1)
        chosen=q.topk(5,dim=-1).indices
        z[:,2]+=(chosen==y[...,None]).any(-1).sum(-1)
        rank=(q>q.gather(-1,y[...,None])).sum(-1)+1
        z[:,3]+=rank.float().reciprocal().sum(-1)
        z[:,4]+=(q.argmax(-1)-y).remainder(p).minimum((y-q.argmax(-1)).remainder(p)).sum(-1)
    return (z/te.shape[1]).cpu().tolist()

def run(p,dev,steps):
    st=time.perf_counter()
    data=[split(p,s,dev) for s in SEEDS]
    tr,te=[torch.stack([r[i] for r in data]) for i in range(2)]
    m=M(p,[seed(p,s,0) for s in SEEDS],dev)
    o=torch.optim.Adam(m.parameters(),lr=LR,betas=(.9,.98),weight_decay=.003*31/p,foreach=True)
    gen=torch.Generator(device=dev).manual_seed(501199+p*101)
    def stream():
        for step in range(0,steps,4096):
            r=torch.rand((4096,3,B),device=dev,generator=gen)
            yield from r.unbind()
    ids=torch.arange(3,device=dev)[:,None]
    rows=[]
    for t,r in enumerate(stream(),1):
        ix=(r*tr.shape[1]).long()
        x=tr[ids,ix]
        o.zero_grad(set_to_none=True)
        z=m(x,fast=True)
        l=F.cross_entropy(z.transpose(1,2),x.sum(-1)%p,reduction='none').mean(-1)
        l.sum().backward()
        o.step()
        if t in C:
            a=diagnostic(m,te,p)
            for s,(acc,ce,top5,mrr,dist) in zip(SEEDS,a):
                rows.append(dict(seed=s,steps=t,accuracy=acc,ce=ce,top5=top5,mrr=mrr,circular_error=dist))
            save(f'extend_{p}.json',dict(mod=p,unique=tr.shape[1],rows=rows,complete=t==steps,secs=time.perf_counter()-st))
            print(f'{p} {t}: mean accuracy {np.mean([r[0] for r in a]):.5f}, total seconds {time.perf_counter()-st:.1f}',flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--mod',nargs='*',type=int,default=P)
    p=a.parse_args()
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    for mod in p.mod:run(mod,torch.device('cuda'),4096 if mod<=251 else 32768)

