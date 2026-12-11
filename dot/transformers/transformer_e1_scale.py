"""Scale E1 without changing the locked mod-31 implementation."""
import argparse, hashlib, json, math, time
from pathlib import Path
import torch
import torch.nn.functional as F
from transformer_calibration import ArithmeticTransformer, split, label

D=Path(__file__).resolve().parent
MODES=(1,7)
ARMS=('soft1','soft7','shuffle1','shuffle7','hard','replay1','replay7')
T=2.
def savejson(f,obj):
    p=f.with_suffix('.tmp');p.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8');p.replace(f)
def savept(f,obj):
    p=f.with_suffix('.tmp');torch.save(obj,p);p.replace(f)
def basis(k,e,p):
    t=torch.arange(p,device=e.device,dtype=e.dtype)*(2*math.pi*k/p)
    return torch.stack((t.cos(),t.sin()),dim=-1)*math.sqrt(2/p)
@torch.no_grad()
def project(m,k):
    p=m.p
    b=basis(k,m.E,p)
    m.E[:p].copy_(b@(b.T@m.E[:p]))
def phase(y,p):
    return ((y[:,None]-torch.arange(p,device=y.device))*(2*math.pi/p))
@torch.no_grad()
def evaluate(m,x,full=False,chunk=512):
    """Align each logit by its correct output before summing. FFT the mean profile."""
    p=m.p
    bins=torch.arange(p,device=x.device)
    wave=2*math.pi*bins.double()/p
    delta_marker=wave.cos()-(7*wave).cos()
    aligned=torch.zeros(p,dtype=torch.float64,device=x.device)
    correct=torch.zeros((),dtype=torch.long,device=x.device)
    ce=aligned.new_zeros(())
    prob=aligned.new_zeros(())
    ab={}
    for k in (1,7,3):
        b=basis(k,m.E,p)
        ab[k]=(torch.cat((m.E[:p]-b@(b.T@m.E[:p]),m.E[p:]),0),aligned.new_zeros(()))
    heads=aligned.new_zeros(m.heads)
    for xx in x.split(chunk):
        y=label(xx,p)
        z=m(xx)
        zi=z.gather(1,(y[:,None]+bins)%p)
        correct+=(z.argmax(-1)==y).sum()
        aligned+=zi.sum(0,dtype=torch.float64)
        ce+=F.cross_entropy(z,y,reduction='none').sum(dtype=torch.float64)
        prob+=(zi/T).softmax(-1).sum(0,dtype=torch.float64)@delta_marker
        for ee,total in ab.values():
            total.add_(F.cross_entropy(m(xx,E=ee),y,reduction='none').sum(dtype=torch.float64))
        if full:
            for h in range(m.heads):
                mask=(torch.arange(m.heads,device=x.device)!=h).float()
                heads[h]+=F.cross_entropy(m(xx,mask_heads=mask),y,reduction='none').sum(dtype=torch.float64)
    n=len(x)
    power=torch.fft.rfft(aligned/(p*n))[1:].abs().square()*4
    ce=ce/n
    ab={k:float(total/n-ce) for k,(_,total) in ab.items()}
    out=dict(accuracy=int(correct)/n,correct=int(correct),n=n,ce=float(ce),
             spectral=float((power[0]-power[6])/power.sum().clamp_min(1e-12)),
             causal=ab[1]-ab[7],ablation=ab,powers=power.tolist(),probability_marker=float(prob/n))
    if full:
        out['head_ce_delta']=(heads/n-ce).tolist()
    return out
def handoff(tr,P):
    yi=label(tr,P).tolist()
    ids=[];sums=set()
    for i,y in enumerate(yi):
        if y not in sums:ids.append(i);sums.add(y)
        if len(ids)==5:break
    assert len(ids)==5
    return tr[ids]
def shuffle(p,y,seed):
    P=p.size(-1)
    q=p.clone()
    for j,k in enumerate(y.tolist()):
        i=torch.arange(P);i=i[i!=k]
        perm=i[torch.randperm(len(i),generator=torch.Generator().manual_seed(seed+1709*j))]
        q[j,i.to(p.device)]=p[j,perm.to(p.device)]
    return q
def childfit(path,cfg,seed,tr,va,packet,found=None,target=None,test=None):
    P=cfg["p"]
    if path.exists():
        x=torch.load(path,map_location=tr.device,weights_only=True)
        assert x["config"]==cfg and x["seed"]==seed and x["found"]==found
        assert (x["incoming"] is None) == (found is not None)
        if target is not None: assert torch.equal(x['incoming'],target)
        return x
    started=time.monotonic()
    torch.manual_seed(seed)
    m=ArithmeticTransformer(P,cfg['d'],4,cfg['activation']).to(tr.device)
    opt=torch.optim.AdamW(m.parameters(),lr=cfg['lr'],weight_decay=cfg.get('founder_wd',cfg['wd']) if found else cfg['wd'],fused=tr.is_cuda)
    yp=label(packet,P)
    batch=cfg["batch"]
    rng=torch.Generator(device=tr.device).manual_seed(seed+43218)
    draws=torch.randint(len(tr),(cfg["steps"],batch),device=tr.device,generator=rng) if len(tr)>batch else None
    if found:
        project(m,found)
    elif target is None:
        target=F.one_hot(yp,num_classes=P).float()
    hist=[]
    for i in range(1,cfg['steps']+1):
        if cfg.get('lr_schedule') == 'cosine_tail':
            t=max(0., (i-1-cfg['steps']/3)/(2*cfg['steps']/3-1))
            opt.param_groups[0]['lr']=cfg['lr']*(.05+.95*(1+math.cos(math.pi*t))/2)
        opt.zero_grad(set_to_none=True)
        xt=tr if draws is None else tr[draws[i-1]]
        y=label(xt,P)
        z=m(xt)
        if found:
            teacher=5*(found*phase(y,P)).cos()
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
        result=dict(config=cfg, examples_seen=min(batch,len(tr))*cfg["steps"], train_wall_seconds=time.monotonic()-started, seed=seed,found=found,model=m.state_dict(),incoming=target,outgoing=(m(packet)/T).softmax(-1),
                    history=hist,test=evaluate(m,test,True) if test is not None else None)
    savept(path,result)
    print(path.parent.name,path.stem,round(time.monotonic()-started,1),{k:round(hist[-1]['validation'][k],5) for k in ('accuracy','spectral','causal')},flush=True)
    return result
def run(cfg,dst,is_test):
    P=cfg["p"]
    assert P>=17 and P%2==1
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
        packet=handoff(tr,P)
        y=label(packet,P)
        saved={}
        for k in MODES:
            saved[k]=childfit(d/f'founder_{k}.pt',cfg,seed,tr,va,packet,found=k,test=te if is_test else None)
        row=lambda x,p:dict(score=x['test'] if is_test else x['history'][-1]['validation'],
                            sha256=hashlib.sha256(p.read_bytes()).hexdigest(),examples_seen=x["examples_seen"], train_wall_seconds=x["train_wall_seconds"])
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
                base=None if k is None else (g0[k] if a.startswith('replay') or g==1 else prior[a])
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
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=('smoke','p61_dev','p61_dev_decay','p61_confirm'))
    a=ap.parse_args()
    q=dict(p=61,roots=[[629117,679123],[629141,679157]],d=96,activation='relu',
           steps=3000,lr=.003,wd=1.,packet_weight=.05,fraction=.8,generations=1,
           device='cuda',warm_fraction=0,batch=512)
    if a.stage=='smoke':
        q.update(p=17,roots=[[629117,679123]],d=24,steps=4,device='cpu',batch=19,generations=2)
    if a.stage=='p61_dev_decay':
        q.update(roots=[[639119,689131],[639157,689167]],steps=6000,lr_schedule='cosine_tail')
    if a.stage=='p61_confirm':
        q=json.loads((D/'transformer_e1_scale_p61_lock.json').read_bytes())
        source=D/'transformer_runs/e1_scale_p61_dev_decay'
        assert hashlib.sha256((source/'result.json').read_bytes()).hexdigest()==q['selection_sha256']
        assert json.loads((source/'provenance_audit.json').read_bytes())['models']==18
    run(q,D/'transformer_runs'/('e1_scale_'+('smoke_v2' if a.stage=='smoke' else a.stage)),False)

if __name__=='__main__': main()
