"""Measure the locked recipe bank with real modular-addition neural students."""
from pathlib import Path
import argparse, sys, math, itertools, time, json
import numpy as np
import torch
import torch.nn.functional as F
D=Path(__file__).resolve().parent
from student import M,evalmod
P=(31,61,127,251,499,997)
STEPS=(1536,2048,4096,8192,16384,32768)
REC=list(itertools.product((.006,.015,.035),(.0008,.008),(.05,.55)))
PART={'train':0,'adapt':1,'test':2,'pilot':3}
N=12
B=96

def task(p,part,i,dev):
    rng=np.random.default_rng(854201+p*6451)
    a,b=np.triu_indices(p)
    x=np.stack([a,b],axis=-1);x=x[rng.permutation(len(x))]
    lim=int(.80*len(x));devpool=x[:lim];test=x[lim:][:512]
    ts=842811+p*16709+PART[part]*1031099+i*4751
    gen=np.random.default_rng(ts)
    order=devpool[gen.permutation(lim)]
    sparse=i%2==0;long=(i//2)%2==0;mode=(1,7)[(i//4+PART[part])%2]
    n=min((16 if sparse else 48)*p,int(len(x)*.64))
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

def calc(p,tasks,dev,weights=None,recovery=None,recovery_every=2048):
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
    snapshots=[]
    checkpoints=sorted({maxstep//8,maxstep//4,maxstep//2,maxstep})
    start_step=0
    signature=dict(version=1,p=p,recipes=REC,task_seeds=[t['seed'] for t in tasks],horizons=[t['steps'] for t in tasks],
                   device=str(dev),torch_version=str(torch.__version__))
    # Minibatch draws are regenerated from the same local seed and full shape.
    # No stochastic operation other than initialization/draw construction occurs below.
    if recovery is not None and recovery.exists():
        record=torch.load(recovery,map_location='cpu',weights_only=True)
        assert record['signature']==signature, (recovery,record['signature'],signature)
        start_step=record['step']
        assert 0<start_step<=maxstep
        snapshots=record['snapshots']
        assert [x['step'] for x in snapshots]==[j for j in checkpoints if j<=start_step]
        with torch.no_grad():
            for w,old in zip(m.parameters(),record['weights'],strict=True):w.copy_(old)
            for g,old in zip(mm,record['first'],strict=True):g.copy_(old)
            for h,old in zip(vv,record['second'],strict=True):h.copy_(old)
        print(f'resume {recovery.name} at {start_step}/{maxstep}',flush=True)
    for step in range(start_step+1,maxstep+1):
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
        if step in checkpoints:
            snapshots.append(dict(step=step,E=m.E.detach().cpu(),U=m.U.detach().cpu()))
        if recovery is not None and (step%recovery_every==0 or step==maxstep):
            tmp=recovery.with_suffix('.tmp')
            torch.save(dict(signature=signature,step=step,snapshots=snapshots,
                weights=[w.detach().cpu() for w in m.parameters()],
                first=[g.cpu() for g in mm],second=[h.cpu() for h in vv]),tmp)
            tmp.replace(recovery)
    if weights is not None:
        torch.save(dict(checkpoints=snapshots,recipes=REC,task_seeds=[x["seed"] for x in tasks],p=p),weights)
    final=[]
    for i,t in enumerate(tasks):
        j=slice(i*len(REC),(i+1)*len(REC))
        history=[]
        for snap in snapshots:
            if snap['step']>t['steps']:continue
            E,U=snap['E'][j].to(dev),snap['U'][j].to(dev)
            class V:
                def __call__(self,XY,E=None):
                    Z=self.E if E is None else E
                    A=torch.arange(len(Z),device=dev)[:,None]
                    return 2*(Z[A,XY[:,:,0]]*Z[A,XY[:,:,1]])@U
            v=V();v.E=E
            a=evalmod(v,t['test'][None,:,:].expand(len(REC),-1,-1),p,True)
            a[:,2:4]*=1. if t['mode']==1 else -1.
            history.append(dict(step=snap['step'],score=a[:,:4].tolist()))
        final.append(dict(context=t['context'],mode=t['mode'],n=t['n'],steps=t['steps'],seed=t['seed'],
                          nscore=len(t['test']),history=history))
    return final

def run(p,part,device):
    folder=D/'bank'/'competence'
    folder.mkdir(parents=True,exist_ok=True)
    prefix=f'{part}_{p}'
    dst=folder/f'{prefix}.json'
    if dst.exists():return
    rows=[]
    start=time.perf_counter()
    from collections import defaultdict
    groups=defaultdict(list)
    for i in range(N):groups[task(p,part,i,device)['steps']].append(i)
    for ids in groups.values():
        batch=1 if p>=499 else 2
        for ix in range(0,len(ids),batch):
            index=ids[ix:ix+batch]
            stem=f"{prefix}_{index[0]:02d}"
            block=folder/f"{stem}.json"
            weight=folder/f"{stem}.pt"
            if block.exists() and weight.exists():
                rows.extend(json.loads(block.read_text(encoding='utf8')))
                continue
            tmp=weight.with_suffix('.tmp')
            resume=None
            if p>=499:
                d=folder/'recovery'
                d.mkdir(exist_ok=True)
                resume=d/f'{stem}.pt'
            chunk=calc(p,[task(p,part,j,device) for j in index],device,tmp,recovery=resume)
            tmp.replace(weight)
            temp=block.with_suffix('.json.tmp')
            temp.write_text(json.dumps(chunk,allow_nan=False),encoding='utf8')
            temp.replace(block)
            rows.extend(chunk)
            print(prefix,index,round(time.perf_counter()-start,2),flush=True)
    temp=dst.with_suffix('.tmp')
    temp.write_text(json.dumps(dict(p=p,part=part,recipes=REC,rows=rows),allow_nan=False),encoding='utf8')
    temp.replace(dst)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--part',nargs='+',choices=tuple(PART),default=('train','adapt','test'))
    ap.add_argument('--mod',nargs='+',type=int,default=(31,))
    args=ap.parse_args()
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    for p in args.mod:
        for part in args.part:run(p,part,torch.device('cuda'))
