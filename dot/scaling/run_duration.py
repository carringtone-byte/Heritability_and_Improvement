"""Exploratory duration control: same generation-one packets; extend clean budget."""
import itertools,time,argparse,math
import torch
import torch.nn.functional as F
from run_scale import P,SEEDS,B,LR,T,LAM,STEPS,M,seed,split,shuffled,evalmod,prob_moment,save

ARMS=('live1','live7','shuffle1','shuffle7')
def run(p,dev):
    st=time.perf_counter()
    data=[split(p,s,dev) for s in SEEDS]
    tr,te,pack=[torch.stack([r[i] for r in data]) for i in range(3)]
    arms=list(itertools.product(range(3),ARMS));ss=[s for s,a in arms]
    pack=pack[ss];y=pack.sum(-1)%p
    ks=torch.tensor([int(a[-1]) for _,a in arms],device=dev)
    delta=(y[...,None]-torch.arange(p,device=dev))*(2*math.pi/p)
    q=(2.5*torch.cos(ks[:,None,None]*delta)).softmax(-1)
    ix=[i for i,(_,a) in enumerate(arms) if a.startswith('shuffle')]
    # Keep the shuffle subbatch dimensions and ordering identical to the locked study.
    q[ix]=shuffled(q[ix],y[ix],p,1,dev)
    m=M(p,[seed(p,SEEDS[s],1) for s in ss],dev)
    o=torch.optim.Adam(m.parameters(),lr=LR,betas=(.9,.98),weight_decay=.003*31/p,foreach=True)
    gen=torch.Generator(device=dev).manual_seed(501199+p*101+3021)
    end=4096 if p<=251 else 8192
    checkpoints=(256,512,1024,2048,4096,8192)
    def stream():
        for _ in range(0,end,STEPS):
            r=torch.rand((STEPS,3,B),device=dev,generator=gen)
            yield from r.unbind()
    ztr=tr[ss];ids=torch.arange(len(ss),device=dev)[:,None]
    rows=[]
    for t,r in enumerate(stream(),1):
        x=ztr[ids,(r[ss]*tr.shape[1]).long()]
        o.zero_grad(set_to_none=True)
        z=m(torch.cat((x,pack),dim=1),fast=True)
        l=F.cross_entropy(z[:,:B].transpose(1,2),x.sum(-1)%p,reduction='none').mean(-1)
        l=l-LAM*T*T*(q*F.log_softmax(z[:,B:]/T,dim=-1)).sum(-1).mean(-1)
        l.sum().backward();o.step()
        if t in checkpoints:
            vals=evalmod(m,te[ss],p,True)
            for (s,a),v in zip(arms,vals):
                sign=1 if a[-1]=='1' else -1
                rows.append(dict(seed=SEEDS[s],arm=a,steps=t,accuracy=float(v[0]),ce=float(v[1]),causal=sign*float(v[2]),held_moment=sign*float(v[3])))
            save(f'duration_{p}.json',dict(p=p,rows=rows,complete=t==end,secs=time.perf_counter()-st))
            print(f'{p} duration {t}: {time.perf_counter()-st:.1f}s',flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--mod',nargs='*',type=int,default=P)
    args=a.parse_args();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    for p in args.mod:run(p,torch.device('cuda'))

