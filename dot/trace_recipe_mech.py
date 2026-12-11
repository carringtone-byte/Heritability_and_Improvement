"""Trace both Fourier lineages across the recipe experiment."""
import argparse, json, math
from pathlib import Path
from statistics import mean
import numpy as np
import torch
from run_recipe_rsi import measure,KEYS,MOD,ARMS,ALIGN
from run_rsi_v4 import Batched,modes,remove,T

def harmonic(z,p,k):
    ang=(p[:,None]-torch.arange(MOD,device=z.device)[None,:])*2*math.pi*k/MOD
    return 2*(z*ang.cos()).mean(-1),2*(z*ang.sin()).mean(-1)

def packet_metrics(z,p,k):
    q=z.div(T).softmax(-1); idx=torch.arange(len(p),device=z.device)
    a,b=harmonic(z,p,k); ar,_=harmonic(z,p,8-k)
    rem=z.clone();rem[idx,p]=-torch.inf
    H=-(q*q.clamp_min(1e-12).log()).sum(-1)
    zpower=(z-z.mean(-1,keepdim=True)).square().mean(-1)
    out=[(a.mean()),(b.mean()),(ar.mean()),((a.square()+b.square())/(2*zpower.clamp_min(1e-8))).mean(),
        (z[idx,p]-rem.amax(dim=-1)).mean(),H.mean(),q[idx,p].mean(),(z.argmax(-1)==p).float().mean()]
    return dict(zip(('cos','sin','rival_cos','target_energy','margin','entropy','p_true','argmax'),map(float,out)))

def exact_decomp(m,test,k):
    E=m.w[0]; b=modes(MOD,k,E.device); proj=b@(b.T@E[:,:MOD])
    p=torch.cat([proj,torch.zeros_like(E[:,MOD:])],1)
    z=m(test);a=m(test,emb=p);c=m(test,emb=remove(E,MOD,k));x=z-a-c
    y=test.sum(-1)%MOD; cp=lambda t:harmonic(t[0],y,k)[0].mean()
    h=[float(cp(v)) for v in (z,a,c,x)]
    assert abs(h[0]-sum(h[1:]))<2e-5
    q=lambda v:float((v[0].argmax(-1)==y).float().mean())
    en=float(proj.square().sum()/E[:,:MOD].square().sum().clamp_min(1e-12))
    return dict(full_amp=h[0],matched_only_amp=h[1],rest_amp=h[2],cross_amp=h[3],
                matched_only_acc=q(a),rest_acc=q(c),embedding_power=en)

def inspect(p):
    z=json.loads((p/'design.json').read_text()); labels=z['labels']; R=len(labels)
    tg=torch.tensor(z['test']); cand=torch.tensor(z['pool'])
    pth=lambda g:p/f'g{g:02d}'
    data=[json.loads(pth(g).with_suffix('.json').read_text()) for g in range(11)]
    tc=torch.tensor(data[0]['teacher_logits'])
    plain=[]
    with torch.no_grad():
        for j in range(1,11):
            m=Batched(MOD,[0]*R,'cpu','bilinear')
            m.load_state_dict(torch.load(pth(j).with_suffix('.pt'),weights_only=True,map_location='cpu'))
            rec=data[j]['recipes']; sub=torch.tensor(data[j]['teacher_logits'])
            last=torch.tensor(data[j-1]['teacher_logits'])
            for i,(s,k,arm) in enumerate(labels):
                if arm not in ('adaptive','frozen_search','global_random'):continue
                u=Batched(MOD,[0],'cpu','bilinear')
                for v,w in zip(u.w,m.w):v.copy_(w[i:i+1])
                pp=rec[i][2]; pp=torch.tensor(pp)
                ff=tc[i//len(ARMS)]
                live=ff if j==1 else last[i]
                src=ff if arm=='frozen_search' else live
                y=cand[pp].sum(-1)%MOD
                a=measure(u,tg,torch.tensor([1 if k==1 else -1]))[0]
                w=exact_decomp(u,tg,k)
                plain.append(dict(g=j,seed=s,k=k,arm=arm,metrics=dict(zip(KEYS,a)),decomp=w,
                                  incoming=packet_metrics(src[pp],y,k),outgoing=packet_metrics(sub[i,pp],y,k),
                                  same_pair_founder=packet_metrics(ff[pp],y,k)))
    return plain

def stats(fac,k,axis='live',cond=None):
    rows=[r for r in fac if r['mode']==k and (cond is None or cond(r))]
    keys=('accuracy','phase','causal')
    return {key:[mean(r[key] for r in rows if r[axis]==b) for b in (0,1)] for key in keys}

def main():
    torch.set_num_threads(2)
    d=Path('.'); rs=[d/'runs'/f'recipe_main{s}' for s in 'AB']
    plain=sum((inspect(p) for p in rs),[])
    fac=sum((json.loads((p/'factorial.json').read_text())['rows'] for p in rs),[])
    out={}
    for k in (1,7):
        xx=[r for r in plain if r['k']==k and r['g']==10 and r['arm']=='adaptive']
        # Report founder-to-live effects at all combinations, and specifically with final optimized recipe.
        out[k]={'factorial_live':stats(fac,k),'final_recipe_live':stats(fac,k,cond=lambda r:r['hparams'] and r['examples']),
                'streams':[]}
        for j in range(1,11):
            y=[r for r in plain if r['k']==k and r['g']==j and r['arm']=='adaptive']
            out[k]['streams'].append(dict(g=j,**{a:{b:mean(r[a][b] for r in y) for b in y[0][a]}
                                              for a in ('metrics','decomp','incoming','outgoing','same_pair_founder')}))
    d=d/'mech';d.mkdir(exist_ok=True)
    (d/'trace.json').write_text(json.dumps(dict(rows=plain,summary=out),indent=2,allow_nan=False))
    for k,s in out.items():
        print(k,json.dumps({a:s[a] for a in ('factorial_live','final_recipe_live')}))
        for j in (0,-1):
            print(s['streams'][j])
if __name__=='__main__':main()
