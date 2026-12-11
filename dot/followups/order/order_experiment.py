import sys, time, json, math, argparse, hashlib
from pathlib import Path
from itertools import product
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from run_rsi_v4 import Batched,T,atomic
from run_recipe_rsi import optimize,measure,KEYS,MOD
from run_blend_sweep import model_inputs

OUT=Path(__file__).resolve().parent
PANELS=[('recipe_mainA','report_seed_A'),('recipe_mainB','report_seed_B'),('mech_confirmC','report_seed_C')]
A,B='ABBA','BAAB'
ARMS={'silent':'....',A:A,B:B}|{f'{p}{i+1}':'.'*i+p+'.'*(3-i) for p in 'AB' for i in range(4)}
NGEN=8

def packet(z,y,pulse):
    if pulse=='.':return z
    a=torch.arange(MOD,device=y.device)[None,:]
    mask=a==y[:,None]
    k={'A':1,'B':7}[pulse]
    q=(2.5*((y[:,None]-a)*(2*math.pi*k/MOD)).cos()).masked_fill(mask,-torch.inf).softmax(-1)
    p=z.masked_fill(~mask,0).sum(-1,keepdim=True)
    w=(.7*z+.3*q*(1-p)).where(~mask,z)
    torch.testing.assert_close(w.sum(-1),torch.ones_like(p[:,0]),atol=2e-6,rtol=0)
    assert (w>=0).all() and torch.equal(w[mask],z[mask])
    return w

def run(name,device):
    st=time.time()
    d,last,hp,_,tr,te,pool,rank=model_inputs(ROOT/'runs'/name,device)
    assert d['steps']==100
    branches={(s,k):(j,last['recipes'][j]) for j,(s,k,a) in enumerate(d['labels']) if a=='adaptive'}
    prev={(s,k,h):torch.tensor(hp['teacher_logits'][j],device=device)[r[2]].div(T).softmax(-1) for (s,k),(j,r) in branches.items() for h in ARMS}
    assert all(len(set((pool[r[2]].sum(-1)%MOD).tolist()))==5 for j,r in branches.values())
    rows=[]
    stored={}
    for g in range(1,NGEN+2):
        keys=[]; probs=[]; recipes=[]; seeds=[]; poolidx=[]
        for (s,k),(j,r) in branches.items():
            idx=r[2]; y=pool[idx].sum(-1)%MOD
            if g<=NGEN:
                arms=[(h,packet(prev[s,k,h],y,seq[g-1] if g<=4 else '.')) for h,seq in ARMS.items()]
            else:
                a,b=prev[s,k,A],prev[s,k,B]
                c=(a+b)/2
                arms=[(f'{h}_from_{p}',v) for h in (A,B) for p,v in ((A,a),(B,b),('common',c))]
            for h,p in arms:
                keys.append((s,k,h));probs.append(p);seeds.append(647435+3137*s+10333*k+5701*g)
                recipes.append((r[0],r[1],[rank[jj] for jj in idx]));poolidx.append(idx)
        # A single batched optimizer call per cohort/generation yields paired arms.
        m=Batched(MOD,seeds,device,'bilinear')
        if g==NGEN+1:
            for i,key in enumerate(keys):
                j=keys.index((key[0],key[1],key[2].replace(A+'_from_',B+'_from_',1))) if key[2].startswith(A+'_from_') else i
                assert torch.equal(probs[i],probs[j]) and recipes[i]==recipes[j] and seeds[i]==seeds[j]
        optimize(m,seeds,recipes,torch.stack(probs),tr,d['steps'],device)
        scores=measure(m,te,torch.ones(len(keys),device=device))
        with torch.no_grad():
            z=m(pool)
            for i,(s,k,h) in enumerate(keys):
                p=z[i,poolidx[i]].div(T).softmax(-1)
                prev[s,k,h]=p
                row=dict(seed=s,k=k,g=g,arm=h,**dict(zip(KEYS,scores[i])))
                rows.append(row)
        if g==NGEN:
            stored['g8_packets']=[(s,k,h,prev[s,k,h].cpu().tolist()) for s,k in branches for h in (A,B)]
        if g==NGEN+1:
            emax=0.0
            for i,(s,k,h) in enumerate(keys):
                if h.startswith(A+'_from_'):
                    j=keys.index((s,k,h.replace(A+'_from_',B+'_from_',1)))
                    emax=max(emax,*[float((w[i]-w[j]).abs().max()) for w in m.w])
                    np.testing.assert_allclose(scores[i],scores[j],atol=2e-5,rtol=0)
            assert emax<2e-5,emax
            stored['crossover_identical_weight_max_abs_diff']=emax
        print(name,g,len(keys),round(time.time()-st,1),flush=True)
    atomic(OUT/f'{name}_order.json',dict(rows=rows,**stored,elapsed_s=time.time()-st))

def score():
    spl=[]
    for names in PANELS:
        v=[row for name in names for row in json.loads((OUT/f'{name}_order.json').read_text())['rows']]
        r={(p['seed'],p['k'],p['g'],p['arm']):p for p in v}
        assert len(r)==len(v)
        ss=sorted({row['seed'] for row in v})
        assert len(ss)==5
        def obs(s,g,h,m):
            return np.mean([r[s,k,g,h][m] for k in (1,7)])
        ans={}
        for g in range(1,10):
            for metric in ('causal','phase','accuracy'):
                for s in ss:
                    if g<=NGEN:
                        raw=obs(s,g,A,metric)-obs(s,g,B,metric)
                        pred=sum(obs(s,g,f'{A[i]}{i+1}',metric)-obs(s,g,f'{B[i]}{i+1}',metric) for i in range(min(g,4)))
                        ans[s,g,metric]=[raw,pred,raw-pred]
                    else:
                        v1=obs(s,g,f'{A}_from_{A}',metric);v2=obs(s,g,f'{A}_from_{B}',metric)
                        ans[s,g,metric]=[v1-v2,0,0]
        spl.append([[[ans[s,g,m] for m in ('causal','phase','accuracy')] for g in range(1,10)] for s in ss])
    z=np.array(spl)
    ix=np.random.default_rng(739911).integers(5,size=(3,20000,5))
    boots=z[np.arange(3)[:,None,None],ix].mean(axis=(0,2))
    v=z.mean(axis=(0,1)); qs=np.quantile(boots,[.025,.975],axis=0)
    test=z[:,:,7,0,2].reshape(-1)
    perms=np.array(list(product((-1,1),repeat=len(test))))@test
    p=float((abs(perms)>=abs(test.sum())-1e-12).mean())
    by_g={str(i+1):{m:{e:[float(v[i,j,k]),*qs[:,i,j,k].tolist()] for k,e in enumerate(('raw','additive','nonadditive')) if i<8 or k==0} for j,m in enumerate(('causal','phase','accuracy'))} for i in range(9)}
    s=dict(results=by_g, primary_sign_flip_p=p, g8_splits=z[:,:,7,0,2].mean(1).tolist(),n_blocks=15)
    atomic(OUT/'ORDER_SUMMARY.json',s)
    print(json.dumps({k:s[k] for k in s if k!='results'}),flush=True)
    for i in range(4,10):print(i,json.dumps(by_g[str(i)]['causal']),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--score',action='store_true')
    ap.add_argument('--device',default='cuda')
    ap.add_argument('--names',nargs='*',default=sum(map(list,PANELS),[]))
    args=ap.parse_args()
    torch.set_num_threads(2)
    if not args.score:
        for name in args.names:
            run(name,torch.device(args.device))
    if all((OUT/f'{name}_order.json').exists() for names in PANELS for name in names):
        score()


