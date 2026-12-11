"""Mode-blind Transformer arithmetic calibration. Local synthetic data only."""
import argparse, hashlib, json, math, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

class ArithmeticTransformer(nn.Module):
    """A single standard attention/MLP block. Only read the '=' token output."""
    def __init__(self,p,d=96,heads=4,activation='relu'):
        super().__init__()
        assert d%heads==0
        self.p,self.d,self.heads,self.activation=p,d,heads,activation
        self.E=nn.Parameter(torch.randn(p+1,d)/math.sqrt(d))
        self.q=nn.Linear(d,d,bias=False)
        self.kv=nn.Linear(d,2*d,bias=False)
        self.o=nn.Linear(d,d,bias=False)
        self.a=nn.Linear(d,4*d,bias=False)
        self.b=nn.Linear(4*d,d,bias=False)
        self.u=nn.Linear(d,p,bias=False)
    def forward(self,x,E=None,mask_heads=None):
        e=self.E if E is None else E
        d,h=self.d,self.heads
        q=self.q(e[-1]).view(h,d//h)
        k,v=self.kv(e).reshape(self.p+1,2,h,d//h).unbind(1)
        qk=(k*q).sum(-1)/math.sqrt(d//h)
        # Exactly softmax attention from the readout to the two operands and itself.
        # The common global shift cancels in the normalization. No positional code.
        t=(qk-qk.amax(0)).exp()
        tv=t[...,None]*v
        i,j=x.unbind(-1)
        z=(tv[i]+tv[j]+tv[-1])/(t[i]+t[j]+t[-1])[...,None]
        if mask_heads is not None:z=z*mask_heads[None,:,None]
        z=self.o(z.flatten(1))+e[-1]
        y=self.a(z)
        act=F.relu(y) if self.activation=='relu' else (F.gelu(y) if self.activation=='gelu' else y.square())
        return self.u(z+self.b(act))

def split(p,seed,fraction):
    x=torch.triu_indices(p,p).T.contiguous()
    perm=torch.randperm(len(x),generator=torch.Generator().manual_seed(seed))
    x=x[perm]; a=int(fraction*len(x));b=a+(len(x)-a)//2
    return x[:a],x[a:b],x[b:]
def label(x,p):return x.sum(-1)%p
def mdata(m,x):
    with torch.no_grad():
        z=m(x)
        return dict(accuracy=float((z.argmax(-1)==label(x,m.p)).float().mean()),ce=float(F.cross_entropy(z,label(x,m.p))))
def fit(cfg,out,read_test=False):
    torch.manual_seed(cfg['seed'])
    d=torch.device(cfg['device'])
    torch.set_num_threads(2)
    tr,va,te=[x.to(d) for x in split(cfg['p'],cfg['split'],cfg['fraction'])]
    m=ArithmeticTransformer(cfg['p'],cfg['d'],4,cfg['activation']).to(d)
    opt=torch.optim.AdamW(m.parameters(),lr=cfg['lr'],weight_decay=cfg['wd'],fused=d.type=='cuda')
    pr=out/'resume.pt'
    start=0; history=[]
    config=dict(cfg,read_test=read_test)
    if (out/'result.json').exists():
        obj=json.loads((out/'result.json').read_bytes())
        assert obj['config']==config
        return obj
    if pr.exists():
        z=torch.load(pr,map_location=d,weights_only=True)
        assert z['config']==config
        m.load_state_dict(z['model']);opt.load_state_dict(z['opt'])
        start=z['step'];history=z['history']
    start_time=time.monotonic()
    g=torch.Generator(device=d).manual_seed(cfg['seed']+43218)
    draws=torch.randint(len(tr),(cfg['steps'],cfg['batch']),device=d,generator=g)
    def ck(name,x):
        f=out/name;t=f.with_suffix('.tmp');torch.save(x,t);t.replace(f)
    for step in range(start+1,cfg['steps']+1):
        x=tr if len(tr)<=cfg['batch'] else tr[draws[step-1]]
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(m(x),label(x,cfg['p']))
        loss.backward();opt.step()
        if step%cfg['every']==0 or step==cfg['steps']:
            row=dict(step=step,train=mdata(m,tr),validation=mdata(m,va))
            print(cfg['activation'],cfg['seed'],row,round(time.monotonic()-start_time,2),flush=True)
            history.append(row)
            ck(f'step_{step:06d}.pt',dict(model=m.state_dict(),config=config,step=step))
            ck('resume.pt',dict(model=m.state_dict(),opt=opt.state_dict(),config=config,step=step,history=history))
    res=dict(config=config,parameters=sum(x.numel() for x in m.parameters()),history=history,
             split_sizes=list(map(len,(tr,va,te))),split_sha256=[hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest() for x in (tr,va,te)],
             endpoint_checkpoint_sha256=hashlib.sha256((out/f'step_{cfg["steps"]:06d}.pt').read_bytes()).hexdigest())
    if read_test:res['test']=mdata(m,te)
    f=out/'result.json';tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps(res,indent=2,allow_nan=False),encoding='utf8');tmp.replace(f)
    return res

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--p',type=int,default=31);ap.add_argument('--d',type=int,default=96)
    ap.add_argument('--split',type=int,default=602729);ap.add_argument('--fraction',type=float,default=.8)
    ap.add_argument('--steps',type=int,default=2400);ap.add_argument('--every',type=int,default=300)
    ap.add_argument('--batch',type=int,default=512);ap.add_argument('--device',default='cuda')
    ap.add_argument('--lr',type=float,default=.003);ap.add_argument('--wd',type=float,default=1.0)
    ap.add_argument('--activation',choices=['relu','gelu','square'],default='relu')
    ap.add_argument('--seed',type=int,default=12113);ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--locked-test',action='store_true',help='Score outer test only at fixed endpoint')
    a=vars(ap.parse_args());out=a.pop('out');out.mkdir(parents=True,exist_ok=True)
    read=a.pop('locked_test'); print(fit(a,out,read).get('test','development only'),flush=True)

if __name__=='__main__':main()
