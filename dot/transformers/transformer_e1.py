"""E1: bounded parent-packet inheritance; smoke, development, locked runs distinct."""
import argparse, hashlib, json, math, time
from pathlib import Path
import torch
import torch.nn.functional as F
from transformer_calibration import ArithmeticTransformer, split, label

D=Path(__file__).resolve().parent
P=31
MODES=(1,7)
ARMS=('soft1','soft7','shuffle1','shuffle7','hard','replay1','replay7')
T=2.
def savejson(f,obj):
    p=f.with_suffix('.tmp');p.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8');p.replace(f)
def savept(f,obj):
    p=f.with_suffix('.tmp');torch.save(obj,p);p.replace(f)
def basis(k,e):
    t=torch.arange(P,device=e.device,dtype=e.dtype)* (2*math.pi*k/P)
    return torch.stack((t.cos(),t.sin()),dim=-1)*math.sqrt(2/P)
@torch.no_grad()
def project(m,k):
    b=basis(k,m.E);m.E[:P].copy_(b@(b.T@m.E[:P]))
def phase(y):
    return ((y[:,None]-torch.arange(P,device=y.device))* (2*math.pi/P))
@torch.no_grad()
def evaluate(m,x,full=False):
    y=label(x,P);ph=phase(y);z=m(x);p=(z/T).softmax(-1)
    ce=F.cross_entropy(z,y)
    v=torch.arange(1,16,device=x.device).view(1,1,-1)*ph[...,None]
    re=(v.cos()*z[...,None]).mean((0,1))*2
    im=(v.sin()*z[...,None]).mean((0,1))*2
    pow=re.square()+im.square()
    ab={}
    for k in (1,7,3):
        b=basis(k,m.E)
        ee=torch.cat((m.E[:P]-b@(b.T@m.E[:P]),m.E[P:]),0)
        aa=m(x,E=ee)
        ab[k]=float(F.cross_entropy(aa,y)-ce)
    out=dict(accuracy=float((z.argmax(-1)==y).float().mean()),correct=int((z.argmax(-1)==y).sum()),n=len(x),ce=float(ce),
             spectral=float((pow[0]-pow[6])/pow.sum().clamp_min(1e-12)),
             causal=ab[1]-ab[7],ablation=ab,powers=pow.tolist(),
             probability_marker=float((p*(ph.cos()-(7*ph).cos())).sum(-1).mean()))
    if full:
        out['head_ce_delta']=[float(F.cross_entropy(m(x,mask_heads=(torch.arange(m.heads,device=x.device)!=h).float()),y)-ce) for h in range(m.heads)]
    return out
def handoff(tr):
    yi=label(tr,P).tolist()
    ids=[];sums=set()
    for i,y in enumerate(yi):
        if y not in sums:ids.append(i);sums.add(y)
        if len(ids)==5:break
    assert len(ids)==5
    return tr[ids]
def shuffle(p,y,seed):
    q=p.clone()
    for j,k in enumerate(y.tolist()):
        i=torch.arange(P);i=i[i!=k]
        perm=i[torch.randperm(len(i),generator=torch.Generator().manual_seed(seed+1709*j))]
        q[j,i.to(p.device)]=p[j,perm.to(p.device)]
    return q
def childfit(path,cfg,seed,tr,va,packet,found=None,target=None,test=None):
    if path.exists():
        x=torch.load(path,map_location=tr.device,weights_only=True)
        assert x['seed']==seed and x['found']==found
        if target is not None: assert torch.equal(x['incoming'],target)
        return x
    t=time.monotonic()
    torch.manual_seed(seed)
    m=ArithmeticTransformer(P,cfg['d'],4,cfg['activation']).to(tr.device)
    opt=torch.optim.AdamW(m.parameters(),lr=cfg['lr'],weight_decay=cfg['wd'],fused=tr.is_cuda)
    y=label(tr,P);yp=label(packet,P)
    if found:
        project(m,found)
        teacher=5*(found*phase(y)).cos()
    elif target is None:
        target=F.one_hot(yp,num_classes=P).float()
    hist=[]
    for i in range(1,cfg['steps']+1):
        opt.zero_grad(set_to_none=True)
        z=m(tr)
        if found:
            loss=(z-z.mean(-1,keepdim=True)-teacher).square().mean()
        else:
            p=m(packet)
            active=target if i>cfg.get('warm_fraction',0.)*cfg['steps'] else F.one_hot(yp,num_classes=P).float()
            loss=F.cross_entropy(z,y)+cfg['packet_weight']*T*T*(-active*F.log_softmax(p/T,-1)).sum(-1).mean()
        loss.backward();opt.step()
        if found:project(m,found)
        if i in (cfg['steps']//4,cfg['steps']//2,cfg['steps']):
            hist.append(dict(step=i,loss=float(loss.detach()),validation=evaluate(m,va)))
    with torch.no_grad():
        result=dict(seed=seed,found=found,model=m.state_dict(),incoming=target,outgoing=(m(packet)/T).softmax(-1),
                    history=hist,test=evaluate(m,test,True) if test is not None else None)
    savept(path,result)
    print(path.parent.name,path.stem,round(time.monotonic()-t,1),{k:round(hist[-1]['validation'][k],5) for k in ('accuracy','spectral','causal')},flush=True)
    return result
def run(cfg,dst,is_test):
    torch.set_num_threads(2)
    dst.mkdir(parents=True,exist_ok=True)
    lock=dst/'manifest.json'
    if lock.exists():
        assert cfg==json.loads(lock.read_bytes())
    else:savejson(lock,cfg)
    report=[]
    for seed,ds in cfg['roots']:
        d=dst/str(seed);d.mkdir(exist_ok=True)
        tr,va,te=[x.to(cfg['device']) for x in split(P,ds,cfg['fraction'])]
        packet=handoff(tr)
        y=label(packet,P)
        saved={}
        for k in MODES:
            saved[k]=childfit(d/f'founder_{k}.pt',cfg,seed,tr,va,packet,found=k,test=te if is_test else None)
        row=lambda x,p:dict(score=x['test'] if is_test else x['history'][-1]['validation'],
                            sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        g0={k:v['outgoing'] for k,v in saved.items()}
        prior={}
        founders={k:row(saved[k],d/f'founder_{k}.pt') for k in MODES}
        fair=[founders[k]['score']['accuracy'] for k in MODES]
        good=min(fair)>=.9 and max(fair)-min(fair)<=.05 and all((1 if k==1 else -1)*founders[k]['score'][m]>0 for k in MODES for m in ('spectral','causal'))
        if is_test:
            # Do not selectively exclude weak founders; keep the full roster.
            print(seed,"founder gate",good,flush=True)
        r=dict(root=seed,split=ds,packet=packet.cpu().tolist(),founders=founders,founder_gate=good,generations=[])
        for g in range(1,cfg['generations']+1):
            arms={}
            for a in ARMS:
                k=int(a[-1]) if a!='hard' else None
                base=g0[k] if a.startswith('replay') or g==1 and k else prior.get(a)
                target=shuffle(base,y,seed+17431*g) if a.startswith('shuffle') else base
                f=d/f'g{g:02d}_{a}.pt'
                x=childfit(f,cfg,seed+100003*g,tr,va,packet,target=target,test=te if is_test else None)
                prior[a]=x['outgoing'];arms[a]=row(x,f)
            r['generations'].append(arms)
        report.append(r)
    a=[]
    for i in range(cfg['generations']):
        rows=[x['generations'][i] for x in report]
        es=lambda m:[.5*sum((1 if k==1 else -1)*(r[f'soft{k}']['score'][m]-r[f'shuffle{k}']['score'][m]) for k in MODES) for r in rows]
        a.append(dict(g=i+1,spectral_paired=es('spectral'),causal_paired=es('causal'),
                      soft_min_accuracy=min(r[f'soft{k}']['score']['accuracy'] for r in rows for k in MODES),
                      hard_min_accuracy=min(r['hard']['score']['accuracy'] for r in rows)))
    savejson(dst/'result.json',dict(locked_test=is_test,roots=report,endpoints=a))
    print(a,flush=True)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=('smoke','dev','locked')); ap.add_argument('--device',default='cuda'); ap.add_argument('--gate',choices=('v1','v2'),default='v1'); ap.add_argument('--tag'); ap.add_argument('--packet-weight',type=float); ap.add_argument('--warm-fraction',type=float,default=0.)
    a=ap.parse_args()
    if a.stage!='smoke':
        entry='locked_calibration' if a.gate=='v1' else 'locked_calibration_v2'
        gate=json.loads((D/'transformer_runs'/entry/'gate.json').read_bytes())
        lock=D/('transformer_calibration_lock.json' if a.gate=='v1' else 'transformer_calibration_lock_v2.json')
        assert gate['arithmetic_pass'] and gate['config_sha256']==hashlib.sha256(lock.read_bytes()).hexdigest()
    q=dict(roots=[[53617,796231]],d=96,activation='relu',steps=4200,lr=.003,wd=1.,packet_weight=.45,fraction=.8,generations=1,device=a.device)
    if a.stage=='smoke':q.update(steps=4,d=24)
    if a.stage=='dev' and a.gate=='v2': q.update(steps=json.loads(lock.read_bytes())['steps'])
    if a.stage=='locked':q=json.loads((D/'transformer_e1_lock.json').read_bytes())
    if a.tag or a.packet_weight is not None or a.warm_fraction:
        assert a.stage=='dev' and a.tag and a.tag.isalnum()
        q['packet_weight']=q['packet_weight'] if a.packet_weight is None else a.packet_weight
        q['warm_fraction']=a.warm_fraction
        assert 0<q['packet_weight']<=1 and 0<=a.warm_fraction<1
    run(q,D/'transformer_runs'/('e1_'+a.stage+('_'+a.tag if a.tag else '')),a.stage=='locked')
if __name__=='__main__':main()
