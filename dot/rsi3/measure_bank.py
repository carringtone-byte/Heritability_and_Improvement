"""Measure the locked recipe bank with real modular-addition neural students."""
from pathlib import Path
import argparse, sys, math, itertools, time, json
import numpy as np
import torch
import torch.nn.functional as F
D=Path(__file__).resolve().parent
from student import M,evalmod
P=(31,61,127,251,499,997)
STEPS=(96,128,256,512,768,1536)
REC=list(itertools.product((.006,.015,.035),(.0008,.008),(.05,.55)))
PART={'train':0,'adapt':1,'test':2}
N=10
B=96

def task(p,part,i,dev):
    rng=np.random.default_rng(124091+p*6451)
    a,b=np.triu_indices(p)
    x=np.stack([a,b],axis=-1);x=x[rng.permutation(len(x))]
    lim=int(.80*len(x));devpool=x[:lim];test=x[lim:][:512]
    ts=92381+p*16709+PART[part]*1031099+i*4751
    gen=np.random.default_rng(ts)
    order=devpool[gen.permutation(lim)]
    sparse=i%2==0;long=(i//2)%2==0;mode=(1,7)[(i//4+PART[part])%2]
    n=min((8 if sparse else 24)*p,int(len(x)*.64))
    train=order[:n]; val=order[n:][:512] if part!='test' else test
    # Equal per-block evaluation shape: n varies by density, test size by purpose.
    valid={tuple(z) for z in val}; assert not valid.intersection(map(tuple,train))
    sel=[];y=set()
    for pair in train:
        a,b=pair;s=int((a+b)%p)
        if s not in y:sel.append(pair);y.add(s)
        if len(y)==5:break
    step=STEPS[P.index(p)]*(2 if long else 1)//2
    return dict(train=torch.tensor(train,device=dev),test=torch.tensor(val,device=dev),packet=torch.tensor(np.array(sel),device=dev),
                n=n,seed=ts,mode=mode,steps=step,context=[1.,-1. if sparse else 1.,1. if long else -1.,1. if mode==1 else -1.])

def calc(p,tasks,dev,weights=None):
    idx=[i for i in range(len(tasks)) for _ in REC]
    st=[tasks[i] for i in idx]
    n=len(st)
    m=M(p,[x['seed'] for x in st],dev)
    with torch.no_grad():
        lr=torch.tensor([r[0] for _ in tasks for r in REC],device=dev)
        wd=torch.tensor([r[1]*31/p for _ in tasks for r in REC],device=dev)
        lam=torch.tensor([r[2] for _ in tasks for r in REC],device=dev)
        maxstep=max(t['steps'] for t in tasks)
        tr=torch.zeros((len(tasks),max(t['n'] for t in tasks),2),device=dev,dtype=torch.long)
        for i,t in enumerate(tasks):tr[i,:t['n']]=t['train']
        gen=torch.Generator(device=dev).manual_seed(99101+st[0]['seed'])
        draw=torch.rand((maxstep,len(tasks),B),device=dev,generator=gen)
        ns=torch.tensor([t['n'] for t in tasks],device=dev)
        pack=torch.stack([x['packet'] for x in st])
        y=pack.sum(-1)%p
        mode=torch.tensor([x['mode'] for x in st],device=dev)
        pp=(2.5*((y[...,None]-torch.arange(p,device=dev))*(2*math.pi/p)*mode[:,None,None]).cos()).softmax(-1)
        assert torch.equal(pp.argmax(-1),y)
        mm=[torch.zeros_like(w) for w in m.parameters()]
        vv=[torch.zeros_like(w) for w in m.parameters()]
        horizon=torch.tensor([t['steps'] for t in st],device=dev)
    ar=torch.arange(len(tasks),device=dev)[:,None]
    for step in range(1,maxstep+1):
        x=tr[ar,(draw[step-1]*ns[:,None]).long()][idx]
        z=m(torch.cat((x,pack),1),fast=True)
        hard=F.cross_entropy(z[:,:B].transpose(1,2),x.sum(-1)%p,reduction='none').mean(-1)
        soft=-4*(pp*F.log_softmax(z[:,B:]/2,dim=-1)).sum(-1).mean(-1)
        for w in m.parameters():w.grad=None
        (hard+lam*soft).sum().backward()
        with torch.no_grad():
            for w,g,h in zip(m.parameters(),mm,vv):
                delta=w.grad+wd[:,None,None]*w
                g.lerp_(delta,.1);h.mul_(.98).addcmul_(delta,delta,value=.02)
                effective=(lr*(horizon>=step))[:,None,None]
                w.add_(-effective*(g/(1-.9**step))/((h/(1-.98**step)).sqrt()+1e-8))
    if weights is not None:
        torch.save(dict(E=m.E.detach().cpu(),U=m.U.detach().cpu(),recipes=REC,task_seeds=[x["seed"] for x in tasks],p=p),weights)
    final=[]
    for i,t in enumerate(tasks):
        j=slice(i*len(REC),(i+1)*len(REC))
        # A lightweight view into just the task's candidate lanes, using full float scoring.
        class V:
            E=m.E[j]
            def __call__(self,XY,E=None):
                Z=self.E if E is None else E
                A=torch.arange(len(Z),device=dev)[:,None]
                return 2*(Z[A,XY[:,:,0]]*Z[A,XY[:,:,1]])@m.U[j]
        a=evalmod(V(),t['test'][None,:,:].expand(len(REC),-1,-1),p,True)
        a[:,2]*=1. if t['mode']==1 else -1.
        X=t['test']
        final.append(dict(context=t['context'],mode=t['mode'],n=t['n'],steps=t['steps'],seed=t['seed'],
                          nscore=len(X),score=a[:,:3].tolist()))
    return final
def run(p,part,dev,reconstruct=False):
    st=time.perf_counter();rows=[]
    for i in range(0,N,2):
        if reconstruct:
            folder=D/'bank'/'weights'
            folder.mkdir(exist_ok=True)
            dst=folder/f'{part}_{p}_{i:02d}.pt'
            weights=dst.with_suffix('.tmp')
        else:weights=None
        rows+=calc(p,[task(p,part,j,dev) for j in range(i,min(i+2,N))],dev,weights)
        if reconstruct:weights.replace(dst)
    out=D/'bank'/f'{part}_{p}.json';out.parent.mkdir(exist_ok=True)
    if reconstruct:
        prior=json.loads(out.read_text(encoding='utf8'))['rows']
        delta=max(abs(o-y) for r,t in zip(rows,prior) for a,b in zip(r['score'],t['score']) for o,y in zip(a,b))
        assert delta<=1e-6 and all({k:v for k,v in a.items() if k!='score'}=={k:v for k,v in b.items() if k!='score'} for a,b in zip(rows,prior))
        (D/'bank'/'weights'/f'{part}_{p}_verified.json').write_text(json.dumps(dict(models=len(rows)*len(REC),replay_max_delta=delta)),encoding='utf8')
        print('weight replay verified',p,part,delta,flush=True)
        return
    tmp=out.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(p=p,part=part,recipes=REC,rows=rows,seconds=time.perf_counter()-st),allow_nan=False),encoding='utf8')
    tmp.replace(out)
    print(part,p,len(rows),round(time.perf_counter()-st,2),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--part',nargs='+',choices=tuple(PART),default=tuple(PART))
    ap.add_argument('--mod',nargs='+',type=int,default=P)
    ap.add_argument("--reconstruct",action="store_true")
    args=ap.parse_args()
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    for p in args.mod:
        for part in args.part:run(p,part,torch.device('cuda'),args.reconstruct)

