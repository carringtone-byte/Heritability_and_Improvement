"""Matched fresh-weight lineages for Fourier fingerprints under five-example distillation."""
import argparse, hashlib, json, math, os, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ARMS=('soft1','soft7','shuffle1','shuffle7','hard','replay1','replay7')
MODES=(1,7)
D=48
H=4
FF=96
T=2.0
LAMBDA=.45

def atomic(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False), encoding='utf8')
    tmp.replace(path)

def fingerprint(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

def weights(p,seed):
    gen=torch.Generator().manual_seed(seed)
    z=lambda *shape: torch.randn(shape,generator=gen)
    return [z(p+1,D)*.4,z(D,D)/math.sqrt(D),z(D,D)/math.sqrt(D),
            z(D,D)/math.sqrt(D),z(D,D)/math.sqrt(D),z(D,FF)/math.sqrt(D),
            z(FF,D)/math.sqrt(FF),z(D,p)/math.sqrt(D)]

class Batched(nn.Module):
    def __init__(self,p,seeds,device,activation='relu'):
        super().__init__()
        self.activation=activation
        fs=[weights(p,int(s)) for s in seeds]
        if activation=='bilinear':
            fs=[[w[0],w[-1]] for w in fs]
        self.w=nn.ParameterList([nn.Parameter(torch.stack(z).to(device)) for z in zip(*fs)])
    def forward(self,xy,emb=None):
        if self.activation=='bilinear':
            E,U=self.w
            e=E if emb is None else emb
            # Mode-agnostic, shared low-rank symmetric factorization.
            return ((e[:,xy[:,0]]*e[:,xy[:,1]])@U)*2
        E,Q,K,V,O,A,B,U=self.w
        e=E if emb is None else emb
        r,h=len(e),D//H
        qe=(e[:,-1:]@Q).view(r,1,H,h)
        k=(e@K).view(r,-1,H,h)
        v=(e@V).view(r,-1,H,h)
        # Only '=' needs to attend: operands and '=' are the three keys/values.
        # No positional embedding: the network is exactly commutative.
        logits=(k*qe).sum(-1)/math.sqrt(h)
        t=torch.exp(logits-logits.amax(dim=1,keepdim=True))
        ta,tb,te=t[:,xy[:,0]],t[:,xy[:,1]],t[:,-1:]
        z=(ta[...,None]*v[:,xy[:,0]]+tb[...,None]*v[:,xy[:,1]]+te[...,None]*v[:,-1:])/(ta+tb+te)[...,None]
        z=z.reshape(r,len(xy),D)@O+e[:,-1:]
        hidden=z@A
        hidden=F.relu(hidden) if self.activation=='relu' else hidden.square()
        return (z+hidden@B)@U

def get_split(p,seed,dev,frac=.5):
    # Group commuted pairs before splitting; otherwise a commutative architecture
    # sees most nominally held-out inputs in training through their swaps.
    pairs=np.array([(a,b) for a in range(p) for b in range(a,p)])
    rng=np.random.default_rng(seed)
    tr0,te0=np.split(pairs[rng.permutation(len(pairs))],[int(frac*len(pairs))])
    tr,te=[np.concatenate((x,x[x[:,0]!=x[:,1]][:,::-1])) for x in (tr0,te0)]
    order=rng.permutation(len(tr0))
    chosen=[]; sums=set()
    for i in order:
        a,b=tr0[i]
        y=int((a+b)%p)
        if y not in sums:
            sums.add(y); chosen.append(int(i))
        if len(chosen)==5:break
    assert len(chosen)==5
    assert not set(map(tuple,tr))&set(map(tuple,te))
    assert all(tuple(pair) in set(map(tuple,tr)) for pair in tr0[chosen])
    return [torch.as_tensor(x,device=dev) for x in (tr,te,tr0[chosen])]

def centered(x):
    return x-x.mean(dim=-1,keepdim=True)

def modes(p,k,dev):
    x=torch.arange(p,device=dev,dtype=torch.float32)* (2*math.pi*k/p)
    return torch.stack((x.cos(),x.sin()),-1)*math.sqrt(2/p)

def remove(e,p,k):
    b=modes(p,k,e.device)
    return torch.cat((e[:,:p]-b@(b.T@e[:,:p]),e[:,p:]),dim=1)

def packet_shuffle(target,labels,key):
    """Permute wrong-class probabilities only. Preserve all masses, max and entropy."""
    a=target.clone()
    for row,y in enumerate(labels.tolist()):
        jj=[i for i in range(a.shape[-1]) if i!=y]
        rng=np.random.default_rng(key+1009*row)
        a[row,jj]=target[row,np.array(jj)[rng.permutation(len(jj))].tolist()]
    return a

@torch.no_grad()
def review(m,train,test,p,probe=True):
    y0=train.sum(-1)%p; y=test.sum(-1)%p
    z0=m(train); z=m(test)
    ac=lambda u,v:(u.argmax(-1)==v).float().mean(-1)
    ce=lambda u,v: -u.log_softmax(-1).gather(-1,v.expand(len(u),-1).unsqueeze(-1)).squeeze(-1).mean(-1)
    def fd(k):
        kk=(y[:,None]-torch.arange(p,device=y.device)[None,:])%p
        phase=kk*(2*math.pi*k/p)
        c=phase.cos(); s=phase.sin()
        pr=(z*c).mean(dim=(1,2))*2
        si=(z*s).mean(dim=(1,2))*2
        return pr,si
    f=[fd(k) for k in range(1,(p+1)//2)]
    powr=torch.stack([a*a+b*b for a,b in f],dim=-1)
    fscore=(powr[:,0]-powr[:,6])/powr.sum(-1).clamp_min(1e-9)
    rows=[dict(train=float(a),test=float(b),ce=float(t),score=float(q),
               amplitude=[float(k[0][i]) for k in f],power=powr[i].cpu().tolist())
           for i,(a,b,t,q) in enumerate(zip(ac(z0,y0),ac(z,y),ce(z,y),fscore))]
    if probe:
        for k in (1,7,3):
            ab=m(test,emb=remove(m.w[0],p,k))
            acc=ac(ab,y); loss=ce(ab,y)-ce(z,y)
            for i,o in enumerate(rows):o[f'ablate{k}']={'accuracy':float(acc[i]),'ce_increase':float(loss[i])}
        for o in rows:o['causal_score']=o['ablate1']['ce_increase']-o['ablate7']['ce_increase']
    return rows

def fit(p,seeds,device,train,test,hand,steps,found=None,teacher=None,cfg=None):
    m=Batched(p,seeds,device,cfg.activation)
    if cfg.optimizer=='adam_l2':
        opt=torch.optim.Adam(m.parameters(),lr=cfg.lr,weight_decay=cfg.wd,betas=(.9,.98))
    else:
        opt=torch.optim.AdamW(m.parameters(),lr=cfg.lr,weight_decay=cfg.wd,betas=(.9,.98))
    y=train.sum(-1)%p; hy=hand.sum(-1)%p
    xy=torch.cat([train,hand],0); R=len(seeds)
    db=torch.arange(p,device=device)
    if found:
        # Founder intervention only; output and embedding preference use identical strength.
        bw=torch.stack([modes(p,k,device) for k in found])
        projector=bw@bw.transpose(-1,-2)
        tlog=torch.stack([5*torch.cos((y[:,None]-db[None,:])*(2*math.pi*k/p)) for k in found])
        tp=F.softmax(tlog/T,-1)
    if found and cfg.founder_project:
        with torch.no_grad():m.w[0][:,:p].copy_(projector@m.w[0][:,:p])
        opt=torch.optim.Adam(m.parameters(),lr=cfg.lr,betas=(.9,.98))
    trace=[]; ci={1,50,100,200,400,800,1200,2000,3000,4000,6000,8000,12000,steps}
    init=[fingerprint(x.detach().cpu().numpy()) for x in m.w]
    for i in range(1,steps+1):
        zz=m(xy); a,b=zz[:,:len(train)],zz[:,len(train):]
        clean=-a.log_softmax(-1).gather(-1,y.expand(R,-1)[...,None]).squeeze(-1).mean(-1)
        if found:
            ee=m.w[0][:,:p]; residual=ee-ee.mean(dim=1,keepdim=True)-projector@ee
            if cfg.founder_project:
                loss=(centered(a)-tlog).square().mean(dim=(1,2))
            else:loss=clean+1.2*T*T*(-(tp*F.log_softmax(a/T,dim=-1)).sum(-1).mean(dim=-1))+cfg.founder_reg*residual.square().mean(dim=(1,2))
        else:
            probs,softmask=teacher
            soft=-T*T*(probs*F.log_softmax(b/T,dim=-1)).sum(-1).mean(-1)
            hard=-b.log_softmax(-1).gather(-1,hy.expand(R,-1)[...,None]).squeeze(-1).mean(-1)
            loss=clean+LAMBDA*torch.where(softmask,soft,hard)
        opt.zero_grad(set_to_none=True);loss.sum().backward();opt.step()
        if found and cfg.founder_project:
            with torch.no_grad():m.w[0][:,:p].copy_(projector@m.w[0][:,:p])
        if i in ci:
            row=review(m,train,test,p,probe=(i==steps))
            trace.append(dict(step=i,rows=row))
    with torch.no_grad():packet=m(hand).detach().cpu()
    return m,trace,packet,init

def run(args):
    p=args.mod
    assert p>14 and math.gcd(7,p)==1
    dev=torch.device(args.device)
    root=Path(args.out)
    root.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(3)
    if dev.type=='cuda':torch.backends.cuda.matmul.allow_tf32=False
    tr,te,hh=get_split(p,args.split,dev,args.frac); yl=hh.sum(-1)%p
    spec={'mod':p,'split':args.split,'seeds':args.seeds,'steps':args.steps,'founder_steps':args.founder_steps,
          'generations':args.gens,'train_frac':args.frac,'activation':args.activation,'lr':args.lr,'optimizer':args.optimizer,'wd':args.wd,'founder_reg':args.founder_reg,'founder_project':args.founder_project,'device':args.device,'torch':torch.__version__,'arms':ARMS,
          'train_pairs':tr.cpu().tolist(),'test_pairs':te.cpu().tolist(),'handoff':hh.cpu().tolist(),'temp':T,'coefficient':LAMBDA}
    if (root/'design.json').exists():
        prior=json.loads((root/'design.json').read_text())
        assert prior==json.loads(json.dumps(spec)),'cannot resume with mismatched configuration'
    else:atomic(root/'design.json',spec)
    seeds=args.seeds
    def save(g,m,trc,pk,init,inc,names):
        stem=root/f'g{g:02d}'
        out=dict(generation=g,arms=names,trace=trc,packets=pk.tolist(),initial_hashes=init,
                 incoming=inc,timestamp=time.time())
        tn=stem.with_suffix('.tmppt')
        torch.save({k:v.detach().cpu() for k,v in m.state_dict().items()},tn)
        tn.replace(stem.with_suffix('.pt'))
        atomic(stem.with_suffix('.json'),out)
    if not (root/'g00.json').exists():
        m,tc,pk,init=fit(p,[1291+31*s for s in seeds for _ in MODES],dev,tr,te,hh,args.founder_steps,found=MODES*len(seeds),cfg=args)
        save(0,m,tc,pk,init,None,[[s,k] for s in seeds for k in MODES])
        print('founders',[(round(r['test'],3),round(r['score'],3)) for r in tc[-1]['rows']],flush=True)
    data=json.loads((root/'g00.json').read_text())
    p0=torch.tensor(data['packets'],device=dev).view(len(seeds),2,5,p)
    for g in range(1,args.gens+1):
        if (root/f'g{g:02d}.json').exists():continue
        if g==1:
            prev=p0[:,[0,1,0,1,0,0,1]]
        else:
            prev=torch.tensor(json.loads((root/f'g{g-1:02d}.json').read_text())['packets'],device=dev).view(len(seeds),len(ARMS),5,p)
        src=prev.clone()
        src[:,5:7]=p0
        probs=(src/T).softmax(-1)
        for j,s in enumerate(seeds):
            # Matched wrong-class permutation (not one shared transformation across inputs).
            for k in (2,3):
                probs[j,k]=packet_shuffle(probs[j,k],yl,62531+100000*s+40001*g)
        mask=torch.tensor([k!='hard' for _ in seeds for k in ARMS],device=dev)
        m,tc,pk,init=fit(p,[80021+997*g+101*s for s in seeds for _ in ARMS],dev,tr,te,hh,args.steps,
                        teacher=(probs.flatten(0,1),mask),cfg=args)
        save(g,m,tc,pk,init,probs.cpu().tolist(),[[s,k] for s in seeds for k in ARMS])
        print(f'g{g:02d}',[(round(r['test'],3),round(r['score'],3)) for r in tc[-1]['rows'][:len(ARMS)]],flush=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--mod',type=int,default=31)
    cli.add_argument('--split',type=int,default=91771)
    cli.add_argument('--seeds',type=int,nargs='+',default=[0])
    cli.add_argument('--steps',type=int,default=1800)
    cli.add_argument('--founder-steps',type=int,default=1600)
    cli.add_argument('--gens',type=int,default=10)
    cli.add_argument('--device',default='cuda')
    cli.add_argument('--frac',type=float,default=.5)
    cli.add_argument('--activation',choices=['relu','square','bilinear'],default='relu')
    cli.add_argument('--lr',type=float,default=.003)
    cli.add_argument('--wd',type=float,default=1.)
    cli.add_argument('--optimizer',choices=['adamw','adam_l2'],default='adamw')
    cli.add_argument('--founder-reg',type=float,default=.6)
    cli.add_argument('--founder-project',action='store_true')
    cli.add_argument('--out',required=True)
    run(cli.parse_args())
