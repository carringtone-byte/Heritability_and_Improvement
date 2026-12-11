import argparse, math, time, itertools, hashlib, json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

OUT=Path(__file__).resolve().parent
P=(31,61,127,251,499,997)
SEEDS=(1021,2039,4051)
MODES=(1,7)
ARMS=('live1','live7','shuffle1','shuffle7','replay1','replay7')
B=128
D=48
LR=.012
T=2.
LAM=.45
CHECK=(128,512,2048,4096)
GEN=10
STEPS=256

def save(f,x):
    p=OUT/f
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf8')
    tmp.replace(p)

def split(p,seed,dev):
    a,b=np.triu_indices(p)
    z=np.stack([a,b],axis=-1)
    rng=np.random.default_rng(34879+seed*7919+p*1009)
    z=z[rng.permutation(len(z))]
    cap=int(len(z)*.72)
    tiers=[min(n,cap) for n in (2*p,6*p,24*p)]
    tr=z[:tiers[-1]]
    te=z[cap:cap+2048]
    assert len(set((tr[:,0]*p+tr[:,1]).tolist())&set((te[:,0]*p+te[:,1]).tolist()))==0
    chosen=[]
    seen=set()
    for i,(a,b) in enumerate(tr[:tiers[0]]):
        y=(int(a)+int(b))%p
        if y not in seen:chosen.append(i);seen.add(y)
        if len(chosen)==5:break
    assert len(chosen)==5
    sha=lambda a:hashlib.sha256(a.astype(np.int64).tobytes()).hexdigest()
    return (torch.tensor(tr,device=dev),torch.tensor(te,device=dev),torch.tensor(tr[chosen],device=dev),
            tiers,dict(train=sha(tr),test=sha(te),packet_orbits=tr[chosen].tolist(),test_count=len(te),tiers=tiers))

class M(nn.Module):
    def __init__(self,p,seeds,dev):
        super().__init__()
        E=[];U=[]
        for s in seeds:
            g=torch.Generator().manual_seed(s)
            E.append(torch.randn(p,D,generator=g)*.4)
            U.append(torch.randn(D,p,generator=g)/math.sqrt(D))
        self.E=nn.Parameter(torch.stack(E).to(dev))
        self.U=nn.Parameter(torch.stack(U).to(dev))
    def forward(self,xy,E=None,fast=False):
        e=self.E if E is None else E
        r=torch.arange(len(e),device=e.device)[:,None]
        z=e[r,xy[:,:,0]]*e[r,xy[:,:,1]]
        if fast and e.is_cuda:
            return 2*torch.bmm(z.half(),self.U.half()).float()
        return 2*torch.bmm(z,self.U)
def seed(p,s,g):
    return 981321+1741*p+811*s+5693*g

def train(p,models,tr,ns,pack,q,dev,steps,check):
    s=[b[0] for b in models]
    g=models[0][1]
    m=M(p,[seed(p,SEEDS[i],g) for i in s],dev)
    o=torch.optim.Adam(m.parameters(),lr=LR,betas=(.9,.98),weight_decay=.003*31/p, foreach=True)
    gen=torch.Generator(device=dev).manual_seed(501199+p*101+3021*g)
    rand=torch.rand((steps,len(SEEDS),B),device=dev,generator=gen)
    tr=tr[s]; ns=torch.tensor(ns,device=dev)
    si=torch.arange(len(s),device=dev)[:,None]
    if q is not None:pack=pack[s]
    checkpoints={}
    for t in range(1,steps+1):
        j=(rand[t-1,s]*ns[:,None]).long()
        x=tr[si,j]
        o.zero_grad(set_to_none=True)
        z=m(torch.cat((x,pack),dim=1) if q is not None else x,fast=True)
        l=F.cross_entropy(z[:,:B].transpose(1,2),x.sum(-1)%p,reduction='none').mean(-1)
        if q is not None:
            l=l-LAM*T*T*(q*F.log_softmax(z[:,B:]/T,dim=-1)).sum(-1).mean(-1)
        l.sum().backward()
        o.step()
        if t in check:checkpoints[t]=check[t](m)
    return m,checkpoints
def prob_moment(pr,xy,p,k):
    y=xy.sum(-1)%p
    phi=(y[...,None]-torch.arange(p,device=y.device))*(2*math.pi/p)
    return (pr*torch.cos(phi*k)).sum(-1).mean(-1)
@torch.no_grad()
def evalmod(m,te,p,ablate=False):
    E=m.E
    if ablate:
        arr=torch.arange(p,device=E.device)*(2*math.pi/p)
        def removed(k):
            u=torch.stack([torch.cos(k*arr),torch.sin(k*arr)],-1)*math.sqrt(2./p)
            return E-u@(u.T@E)
        sub=[removed(1),removed(7)]
    sums=torch.zeros((len(E),5),device=E.device)
    for x in te.split(256,1):
        y=x.sum(-1)%p
        z=m(x)
        sums[:,0]+=(z.argmax(-1)==y).sum(-1)
        a=F.cross_entropy(z.transpose(1,2),y,reduction='none')
        sums[:,1]+=a.sum(-1)
        if ablate:
            def loss(e):return F.cross_entropy(m(x,E=e).transpose(1,2),y,reduction='none')
            sums[:,2]+=(loss(sub[0])-loss(sub[1])).sum(-1)
            yphi=(y[...,None]-torch.arange(p,device=y.device))*(2*math.pi/p)
            pr=(z/T).softmax(-1)
            sums[:,3]+=(pr*(yphi.cos()-(7*yphi).cos())).sum((-1,-2))
    return (sums/te.shape[1]).cpu().numpy()
def dtypehash(p,seed,g):
    return 8009+409*p+10037*seed+6067*g
def shuffled(q,target,p,g,dev):
    gen=torch.Generator(device=dev).manual_seed(dtypehash(p,223,g))
    wrong=(target[...,None]!=torch.arange(p,device=dev))
    idx=((torch.arange(p,device=dev)[None,None,:]+0*target[...,None]).expand_as(q))[wrong].reshape(*target.shape,p-1)
    pos=torch.rand(idx.shape,device=dev,generator=gen).argsort(-1)
    vals=q.gather(-1,idx)
    dst=q.clone().scatter_(-1,idx,vals.gather(-1,pos))
    assert torch.equal(q[~wrong],dst[~wrong])
    assert torch.equal(vals.sort(-1).values,dst.gather(-1,idx).sort(-1).values)
    return dst

def run(p,dev,kind):
    st=time.perf_counter()
    sets=[split(p,s,dev) for s in SEEDS]
    tr,te,pack=[torch.stack([r[i] for r in sets]) for i in range(3)]
    tiers=sets[0][3]
    metadata=dict(modulus=p,params=96*p,device=str(dev),torch=torch.__version__,seeds=list(SEEDS),splits=[r[4] for r in sets])
    rows=[]
    if kind=='data':
        labels=[(s,t) for s in range(3) for t in range(3)]
        ite=te[[s for s,t in labels]]
        ck={k:lambda m:evalmod(m,ite,p) for k in CHECK}
        _,stages=train(p,[(s,0) for s,t in labels],tr,[tiers[t] for s,t in labels],None,None,dev,max(CHECK),ck)
        for step,a in stages.items():
            for (s,t),row in zip(labels,a):
                rows.append(dict(seed=SEEDS[s],tier=t,unique=tiers[t],steps=step,examples=step*B,accuracy=float(row[0]),ce=float(row[1])))
        save(f'data_{p}.json',dict(metadata=metadata,rows=rows,secs=time.perf_counter()-st))
    else:
        labels=list(itertools.product(range(3),ARMS))
        ss=[s for s,a in labels]
        pack_a=pack[ss]
        y=pack_a.sum(-1)%p
        mode=torch.tensor([int(a[-1]) for _,a in labels],device=dev)
        sign=torch.where(mode==1,1.,-1.)
        delta=(y[...,None]-torch.arange(p,device=dev))*(2*math.pi/p)
        founder=(2.5*torch.cos(mode[:,None,None]*delta)).softmax(-1)
        assert torch.equal(founder.argmax(-1),y)
        prev=founder
        for g in range(1,GEN+1):
            q=prev.clone()
            ix=[i for i,(_,a) in enumerate(labels) if a.startswith('shuffle')]
            q[ix]=shuffled(q[ix],y[ix],p,g,dev)
            ix=[i for i,(_,a) in enumerate(labels) if a.startswith('replay')]
            q[ix]=founder[ix]
            m,_=train(p,[(s,g) for s,a in labels],tr,[tiers[-1]]*len(labels),pack,q,dev,STEPS,{})
            a=evalmod(m,te[ss],p,True)
            with torch.no_grad():
                prev=(m(pack_a)/T).softmax(-1)
                pin=(prob_moment(q,pack_a,p,1)-prob_moment(q,pack_a,p,7))*sign
                pout=(prob_moment(prev,pack_a,p,1)-prob_moment(prev,pack_a,p,7))*sign
            pin,pout=pin.cpu().numpy(),pout.cpu().numpy()
            for i,((s,arm),row) in enumerate(zip(labels,a)):
                si=1 if arm[-1]=='1' else -1
                rows.append(dict(seed=SEEDS[s],gen=g,arm=arm,unique=tiers[-1],steps=STEPS,
                    accuracy=float(row[0]),ce=float(row[1]),causal=si*float(row[2]),
                    held_moment=si*float(row[3]),incoming=float(pin[i]),outgoing=float(pout[i])))
            save(f'lineage_{p}.json',dict(metadata=metadata,rows=rows,completed_gene=g,secs=time.perf_counter()-st))
            print(f'{p} lineage G{g}, {time.perf_counter()-st:.1f}s',flush=True)
    print(f'{p} {kind} completed {time.perf_counter()-st:.1f}s',flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('kind',choices=['data','lineage']);a.add_argument('--mod',nargs='*',type=int,default=P);a.add_argument('--device',default='cuda')
    args=a.parse_args();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    for p in args.mod:run(p,torch.device(args.device),args.kind)

