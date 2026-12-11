"""Read-only exploratory mechanistic assay for archived numeric Transformers.
Uses original validation only; never scores, opens or modifies test artifacts."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import argparse, csv, hashlib, json, math, re
import numpy as np
import torch
from torch.nn import functional as F
from transformer_calibration import ArithmeticTransformer, split, label

BASE=Path(__file__).resolve().parent/'transformer_runs'
OUT=BASE/'transformer_full_interp'/'numeric'
def js(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def specs():
    meta=lambda b:js(BASE/b/'manifest.json')
    b='p31_packet_g10'; c=meta(b); audit=js(BASE/b/'audit.json')
    assert audit['manifest_sha']==sha(BASE/b/'manifest.json')
    for r,s in c['roots']:
        for k in [1,7]:
            for g,arm in [(0,'founder')]+[(g,a) for g in range(1,11) for a in ['early_live','continuous_live','early_replay','early_shuffle']]:
                name=f'founder{k}_02700.pt' if not g else f'g{g:02d}_k{k}_{arm}_09000.pt'
                rel=f'{r}/{name}'
                yield b,31,r,s,c['frac'],k,g,arm,name,audit['hashes'][rel]
    for b in ['e1_scale_p61_confirm','e1_scale_p127_dev_half_indep','e1_scale_p127_dev_split_wd']:
        c=meta(b)
        rr=js(BASE/b/'result.json')['roots']
        by={r['root']:r for r in rr}
        for r,s in c['roots']:
            for f in sorted((BASE/b/str(r)).glob('*.pt')):
                m=re.fullmatch(r'g(\d+)_(.+?)([17])?\.pt',f.name)
                if m:
                    g,arm,k=m.groups(); g=int(g)
                    if g not in [1,5,10]: continue
                    expected=by[r]['generations'][g-1][arm+(k or '')]['sha256']
                else:
                    if not f.name.startswith('founder_'): continue
                    k=f.stem[-1];g=0;arm='founder';expected=None
                yield b,c['p'],r,s,c['fraction'],int(k or 0),g,arm,f.name,expected

    for b2 in ['p31_packet_timing','p31_dose_duration']:
        m=meta(b2); audit=js(BASE/b2/'audit.json')
        assert (audit.get('manifest_sha') or audit.get('manifest_hash'))==sha(BASE/b2/'manifest.json')
        for r,s in m['roots']:
            for rel,expected in audit['hashes'].items():
                rr,name=rel.replace('\\','/').split('/')
                if int(rr)!=r:continue
                hit=re.fullmatch(r'(?:(?:k|founder)([17])_)?([a-z_]*?)_?(\d{5})\.pt',name)
                if not hit:continue
                mode,arm,step=hit.groups()
                if name.startswith('founder'):arm='founder'
                yield b2,31,r,s,m['frac'],int(mode or 0),int(step),arm,name,expected
    b2='e1_locked'; m=meta(b2)
    archived=js(BASE/b2/'result.json')['roots']; corrected=js(BASE/'e1_mod31_hard_correction'/'result.json')['roots']
    for rdata,cdata in zip(archived,corrected):
        r,s=(rdata[n] for n in ['root','split'])
        assert r==cdata['root'] and s==cdata['split']
        for k in [1,7]:
            f=f'founder_{k}.pt'
            yield b2,31,r,s,m['fraction'],k,0,'founder',f,rdata['founders'][str(k)]['sha256']
        for g in [1,5,10]:
            for arm in ['soft1','soft7','shuffle1','shuffle7','replay1','replay7']:
                expected=rdata['generations'][g-1][arm]['sha256']
                yield b2,31,r,s,m['fraction'],int(arm[-1]),g,arm[:-1],f'g{g:02d}_{arm}.pt',expected
            family=b2 if g==1 else 'e1_mod31_hard_correction'
            expected=cdata['generations'][g-1]['sha256']
            yield family,31,r,s,m['fraction'],0,g,'hard',f'g{g:02d}_hard.pt',expected

    b='e2_sixhour_pilot'; c=meta(b); search=js(BASE/b/'search.json')
    for row in search['roots']:
        r,s,k,arm=(row[n] for n in ['root','split','mode','arm'])
        for rnd in row['rounds']:
            g=rnd['g']; i=rnd['winner']
            if g in [1,5,10]:
                yield b,31,r,s,.72,k,g,arm,rnd['candidate_paths'][i],rnd['candidate_sha256'][i]
    factor_hash={(rr['root'],f['path']):f['sha256'] for rr in search['roots'] for f in rr['factorial']}
    for r,s in c['roots']:
        for f in sorted((BASE/b/str(r)).glob('*_factor_*.pt')):
            m=re.fullmatch(r'm([17])_(factor_[01]{3})_r\d+\.pt',f.name)
            if m:
                k,arm=m.groups(); yield b,31,r,s,.72,int(k),11,arm,f.name,factor_hash.get((r,f.name))
    b='e3_sixhour'; c=meta(b); done=set(js(BASE/b/'analysis.json')['roots'])
    for r,s in c['roots']:
        if r not in done:continue
        for k in [1,7]:
            for arm in c['arms']:
                yield b,31,r,s,c['cfg']['fraction'],k,1,arm,f'k{k}_{arm}.pt',None
    b='e5_sixhour_bank'; c=meta(b); audit=js(BASE/b/'bank_dev.json')
    for row in audit['rows']:
        if row['group']!='assessment' or row['replica']!=1:continue
        r,s,k,i,rep=(row[n] for n in ['root','split','mode','recipe','replica'])
        yield b,31,r,s,c['cfg']['fraction'],k,10,f'recipe{i}',f'k{k}_r{rep}_a{i}.pt',row['sha256']
    for b in ['scaling_p31_matched_6k','scaling_p61_matched_6k','scaling_p127_dev_6k','scaling_p251_dev_6k','scaling_p251_dev_12k','scaling_p499_dev_6k','scaling_p997_dev_6k']:
        for rec in sorted((BASE/b).glob('*/result.json')):
            cfg=js(rec)['config']; p,r,s,f=(cfg[n] for n in ['p','seed','split_seed','fraction'])
            for fpath in sorted(rec.parent.glob('step_*.pt')):
                g=int(fpath.stem.split('_')[1])
                expected=js(rec)['checkpoint_sha256'] if g==cfg['steps'] else None
                yield b,p,r,s,f,0,g,'arithmetic',str(fpath.relative_to(BASE/b)),expected

def forpart(m,x,k=0,v=0,mode=1,sign=1,fixed=None):
    """Return per-head attention outputs and softmax, optionally edit key/value Fourier plane on first operand."""
    p,d,h=m.p,m.d,m.heads; e=m.E
    q=m.q(e[-1]).view(h,-1)
    kk,vv=m.kv(e).reshape(p+1,2,h,-1).unbind(1)
    i,j=x.unbind(-1); ij=torch.stack((i,j,torch.full_like(i,p)),1)
    keys=kk[ij]; vals=vv[ij]
    if k or v:
        b=basis(mode,p,e); plane=b@(b.T@e[:p]); delta=plane.roll(-sign*pow(mode,-1,p),0)-plane
        dk,dv=m.kv(delta).reshape(p,2,h,-1).unbind(1)
        if k:keys[:,0]+=dk[i]
        if v:vals[:,0]+=dv[i]
    att=(keys*q).sum(-1)/math.sqrt(d//h)
    alpha=att.softmax(1) if fixed is None else fixed.expand_as(att)
    return (alpha[...,None]*vals).sum(1),alpha

def basis(k,p,e):
    theta=torch.arange(p,dtype=torch.float64,device=e.device)* (2*math.pi*k/p)
    return (torch.stack((theta.cos(),theta.sin()),1)*math.sqrt(2/p)).to(e.dtype)

def compose(m,h):
    r=m.o(h.flatten(1))+m.E[-1]
    a=m.a(r)
    a=F.relu(a) if m.activation=='relu' else F.gelu(a) if m.activation=='gelu' else a.square()
    w=m.b(a)
    return m.u(r+w),m.u(r),m.u(w)

def best_modes(z,y,p):
    f=torch.fft.rfft(z.double(),dim=-1)
    a=torch.arange(f.shape[-1],dtype=torch.float64)
    # Remove static class spectrum common to every input before selecting dominant train mode.
    f=f-f.mean(0)
    c=torch.exp(2j*math.pi/p*y[:,None]*a[None,:])
    rank=torch.argsort((f*c).mean(0).abs()[1:],descending=True)+1
    return rank.tolist()

def phase(z,y,b):
    h=z@b; ideal=b[y]*math.sqrt(len(b)/2)
    real=(h*ideal).sum(1)
    imag=(h*torch.stack((-ideal[:,1],ideal[:,0]),1)).sum(1)
    cos=real/h.norm(dim=1).clamp_min(1e-10)
    return [float(real.mean()),float(imag.mean()),float(cos.mean())]

def acc(z,y):
    return float((z.argmax(1)==y).double().mean())
def ce(z,y):
    return float(F.cross_entropy(z,y))

def subset(h,seed,cap):
    if len(h)<=cap:return h
    return h[torch.randperm(len(h),generator=torch.Generator().manual_seed(seed))[:cap]]

def assay(m,tr,x,intended,seed):
    p=m.p;y=label(x,p);yt=label(tr,p)
    h,al=forpart(m,x); ht,at=forpart(m,tr)
    # The routing freeze averages both operand roles symmetrically, and preserves mean readout weight.
    frozen=at.mean(0,keepdim=True)
    frozen[:,:2]=frozen[:,:2].mean(1,keepdim=True)
    hf,_=forpart(m,x,fixed=frozen); hu,_=forpart(m,x,fixed=torch.full_like(frozen,1/3))
    z,pre,ml=compose(m,h); zf,pf,mf=compose(m,hf); zu,_,_=compose(m,hu)
    assert torch.allclose(z,m(x),atol=3e-4,rtol=5e-5)
    assert torch.allclose(z,pre+ml,atol=3e-4,rtol=5e-5)
    ordered=best_modes(compose(m,ht)[0],yt,p); target=intended or ordered[0]
    rival=next(j for j in ordered if j!=target); b=basis(target,p,z)
    members=[tuple(i for i in range(4) if mask&(1<<i)) for mask in range(16)]
    vals=[]; phs=[]; utils=[]
    for S in members:
        mask=torch.zeros(4);mask[list(S)]=1
        zc,_,_=compose(m,h*mask[None,:,None])
        vals.append(acc(zc,y)); utils.append(math.log(p)-ce(zc,y));phs.append(phase(zc,y,b)[0])
    def game(scores):
        d=[]; sh=[0.]*4
        for mask,S in enumerate(members):
            d.append(sum(((-1)**(len(S)-len(T)))*scores[j] for j,T in enumerate(members) if (mask&j)==j))
            if mask:
                for i in S:sh[i]+=d[-1]/len(S)
        assert abs(sum(sh)-(scores[-1]-scores[0]))<1e-5
        return dict(values=scores,interactions=d,shapley=sh,order_abs=[sum(abs(d[j]) for j,S in enumerate(members) if len(S)==n) for n in range(1,5)])
    base=z.argmax(1); good=base==y
    kv={}
    for mode,tag in [(target,'target'),(rival,'rival')]:
        inv=pow(mode,-1,p)
        for key,(k,v) in {'K':(1,0),'V':(0,1),'KV':(1,1)}.items():
            yy=[]
            for sign in (-1,1):
                zs,aa=compose(m,forpart(m,x,k,v,mode,sign)[0])[0],None
                j=zs.argmax(1)
                yy.append([float((j==((y+sign*inv)%p)).double().mean()),float((j==((base+sign*inv)%p)).double().mean()),
                           float((j==base).double().mean()),float((j[good]==((y[good]+sign*inv)%p)).double().mean()) if good.any() else None])
            kv[tag+'_'+key]=yy
    return dict(n=len(x),train_n=len(tr),dominant=ordered[0],target=target,rival=rival,
                accuracy={name:acc(u,y) for name,u in [('full',z),('pre',pre),('mlp',ml),('frozen',zf),('frozen_pre',pf),('frozen_mlp',mf),('uniform',zu),('target_only',z@b@b.T)]},
                ce={name:ce(u,y) for name,u in [('full',z),('pre',pre),('mlp',ml),('frozen',zf),('uniform',zu)]},
                phase={name:phase(u,y,b) for name,u in [('full',z),('pre',pre),('mlp',ml),('frozen',zf),('frozen_pre',pf),('frozen_mlp',mf),('uniform',zu)]},
                route_l1=float((al-frozen).abs().sum(1).mean()), mean_route=frozen.squeeze(0).tolist(),
                coalition_accuracy=game(vals),coalition_utility=game(utils),coalition_phase=game(phs),kv=kv)

@torch.no_grad()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true');a=ap.parse_args()
    torch.set_num_threads(2);OUT.mkdir(parents=True,exist_ok=True)
    cfg=list(specs())
    if a.smoke:
        first={}
        for row in cfg:first.setdefault(row[0],row)
        cfg=list(first.values())
    kind='smoke' if a.smoke else 'full'
    rows=[]; splits={}
    stream=OUT/f'numeric_{kind}.jsonl'
    with stream.open('w',encoding='utf-8') as dst:
        for i,(family,p,r,s,f,k,g,arm,name,expected) in enumerate(cfg):
            base=BASE/family
            file=base/(name if '/' in name or '\\' in name else f'{r}/{name}')
            digest=sha(file)
            if expected is not None:assert digest==expected,str(file)
            ck=torch.load(file,map_location='cpu',weights_only=True); model=ck['model']
            m=ArithmeticTransformer(p,model['E'].shape[1],4,ck.get('config',{}).get('activation','relu')).eval()
            m.load_state_dict(model)
            ident=(p,s,f)
            if ident not in splits:
                tr,va,_=split(p,s,f)
                splits[ident]=subset(tr,s+8021,1536),subset(va,s+12021,1024),len(va)
            tr,va,vn=splits[ident]
            out=assay(m,tr,va,k,s)
            row=dict(family=family,p=p,root=r,split=s,fraction=f,mode=k,generation=g,arm=arm,path=file.relative_to(BASE).as_posix(),
                     sha256=digest,verified_archival_hash=bool(expected),validation_population=vn,**out)
            rows.append(row);dst.write(json.dumps(row,allow_nan=False)+'\n');dst.flush()
            if (i+1)%50==0 or a.smoke:print(i+1,len(cfg),family,flush=True)
    print(len(rows),stream,flush=True)

if __name__=='__main__':
    main()

