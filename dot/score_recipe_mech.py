"""Compute paired loss estimates, average output gradient components and repair scores."""
import json,math,random
from pathlib import Path
from statistics import mean
import numpy as np

P=Path('mech')
paths=[Path('runs')/f'recipe_main{a}' for a in 'AB']

def bootstrap(xs):
    rng=random.Random(12281)
    z=sorted(mean(rng.choices(xs,k=len(xs))) for _ in range(16000))
    return [mean(xs),z[400],z[15599],sum(v>0 for v in xs)]

def gradients():
    out={}
    for k in (1,7):
        rows=[]
        for path in paths:
            d=json.loads((path/'design.json').read_text());t=(path/'g10.json');last=json.loads(t.read_text())
            p9=json.loads((path/'g09.json').read_text());f0=json.loads((path/'g00.json').read_text())
            pool=np.array(d['pool'])
            for idx,(s,m,a) in enumerate(d['labels']):
                if m!=k or a!='adaptive':continue
                picks=last['recipes'][idx][2]
                y=pool[picks].sum(-1)%31
                angles=(y[:,None]-np.arange(31)[None,:])*(2*math.pi/31)
                c=np.cos(k*angles);r=np.cos((8-k)*angles);h=np.eye(31)[y]
                io=[np.array(f0['teacher_logits'][idx//5])[picks],np.array(p9['teacher_logits'][idx])[picks]]
                dis=[]
                for z in io:
                    x=np.exp((z-z.max(-1,keepdims=True))/2);q=x/x.sum(-1,keepdims=True)
                    dis.append([np.mean(np.sum(q*c,axis=-1)),np.mean(np.sum(q*r,axis=-1))])
                rows.append(dict(seed=s,hard=[float(np.mean(np.sum(h*c,axis=-1))),float(np.mean(np.sum(h*r,axis=-1)))],
                                 founder=[float(x) for x in dis[0]],live=[float(x) for x in dis[1]]))
        out[k]={'rows':rows,**{a:[mean(r[a][j] for r in rows) for j in (0,1)] for a in ('hard','founder','live')}}
    return out

def g10_effect():
    F=sum((json.loads((p/'factorial.json').read_text())['rows'] for p in paths),[])
    S={}
    for k in (1,7):
        S[k]={}
        for cfg in ('all','final'):
            f=[r for r in F if r['mode']==k and (cfg=='all' or (r['hparams'] and r['examples']))]
            zz={}
            for a in ('accuracy','phase','causal'):
                v=[mean(r[a] for r in f if r['seed']==s and r['live']==1)-mean(r[a] for r in f if r['seed']==s and not r['live']) for s in sorted({r['seed'] for r in f})]
                zz[a]=bootstrap(v)
            S[k][cfg]=zz
    return S

def aggregate(fs):
    S=[json.loads(f.read_text()) for f in fs]
    d={}
    for g in S[0]['summary']:
        a={}
        for arm,modes in S[0]['summary'][g].items():
            a[arm]={k:{p:mean(x['summary'][g][arm][k][p] for x in S) for p in modes[k]} for k in modes}
        d[g]=a
    return d

def main():
    out=dict(gradients=gradients(),effects=g10_effect())
    for kind,fs in [('one',list(P.glob('recipe_main?_one.json'))),
                    ('chain',list(P.glob('recipe_main?_chain.json'))),
                    ('light',[P/'mech_confirmC_chain_light.json'])]:
        if not all(f.exists() for f in fs) or not fs:continue
        out[kind]=s=aggregate(fs)
        last=s[str(len(s))]
        print(kind)
        def gt(v,a):return mean(v[k][a] for k in ('1','7'))
        live=last['live']
        for a,m in last.items():
            print(a, f"acc={gt(m,'accuracy'):.4f} causal={gt(m,'causal'):.4f} gate={gt(m,'gate'):.4f}",
                  'PASSED' if gt(m,'accuracy')>=gt(live,'accuracy')-.02 and gt(m,'causal')>=gt(live,'causal')+.1 else '')
    print(json.dumps({k:v for k,v in out.items() if k in ('effects','gradients')}))
    (P/'MECH_SUMMARY.json').write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
