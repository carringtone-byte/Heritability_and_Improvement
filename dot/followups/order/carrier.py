"""Controlled slot timing on a neutral, always-active background."""
import json, time
import numpy as np
import torch
from order_experiment import ROOT, OUT, PANELS, A, B, model_inputs, Batched, T, MOD, optimize, measure, packet, atomic

SEQS={'neutral':'CCCC'}|{f'{p}{j+1}':'C'*j+p+'C'*(3-j) for p in 'AB' for j in range(4)}
def run(name,device):
    st=time.time()
    d,last,hp,_,tr,te,pool,rank=model_inputs(ROOT/'runs'/name,device)
    branches={(s,k):(j,last['recipes'][j]) for j,(s,k,a) in enumerate(d['labels']) if a=='adaptive'}
    prev={(s,k,h):torch.tensor(hp['teacher_logits'][j],device=device)[r[2]].div(T).softmax(-1) for (s,k),(j,r) in branches.items() for h in SEQS}
    rows=[]
    for g in range(1,9):
        keys=[]; probs=[]; recipes=[]; seeds=[]; poolidx=[]
        for (s,k),(j,r) in branches.items():
            idx=r[2]; y=pool[idx].sum(-1)%MOD
            for h,seq in SEQS.items():
                z=prev[s,k,h]
                e=seq[g-1] if g<=4 else '.'
                p=0.5*(packet(z,y,'A')+packet(z,y,'B')) if e=='C' else packet(z,y,e)
                torch.testing.assert_close(p.gather(-1,y[:,None]),z.gather(-1,y[:,None]),atol=0,rtol=0)
                keys.append((s,k,h));probs.append(p);seeds.append(647435+3137*s+10333*k+5701*g)
                recipes.append((r[0],r[1],[rank[jj] for jj in idx]));poolidx.append(idx)
        m=Batched(MOD,seeds,device,'bilinear')
        optimize(m,seeds,recipes,torch.stack(probs),tr,d['steps'],device)
        scores=measure(m,te,torch.ones(len(keys),device=device))
        with torch.no_grad():
            z=m(pool)
            for i,(s,k,h) in enumerate(keys):
                prev[s,k,h]=z[i,poolidx[i]].div(T).softmax(-1)
                rows.append(dict(seed=s,k=k,g=g,arm=h,causal=scores[i][3]))
    atomic(OUT/f'{name}_carrier.json',dict(rows=rows,elapsed_s=time.time()-st))
    print(name,time.time()-st,flush=True)

def score():
    arr=[]
    for cohort in PANELS:
        raw=[r for n in cohort for r in json.loads((OUT/f'{n}_order.json').read_text())['rows'] if r['arm'] in (A,B)]
        cr=[r for n in cohort for r in json.loads((OUT/f'{n}_carrier.json').read_text())['rows']]
        assert len(cr)==5*2*8*9
        assert len(raw)==5*2*8*2
        raw={(r['seed'],r['k'],r['g'],r['arm']):r['causal'] for r in raw}
        cr={(r['seed'],r['k'],r['g'],r['arm']):r['causal'] for r in cr}
        def data(seed,g):
            a=np.mean([raw[seed,k,g,A]-raw[seed,k,g,B] for k in (1,7)])
            b=np.mean([sum(cr[seed,k,g,f'{A[i]}{i+1}']-cr[seed,k,g,f'{B[i]}{i+1}'] for i in range(min(g,4))) for k in (1,7)])
            return [a,b,a-b]
        arr.append([[data(s,g) for g in range(1,9)] for s in sorted({s for s,k,g,h in raw})])
    z=np.array(arr)
    ix=np.random.default_rng(739911).integers(5,size=(3,20000,5))
    bs=z[np.arange(3)[:,None,None],ix].mean(axis=(0,2))
    v=z.mean(axis=(0,1));qs=np.quantile(bs,[.025,.975],axis=0)
    vals={str(g+1):{n:[v[g,i],*qs[:,g,i]] for i,n in enumerate(('raw','carrier','residual'))} for g in range(8)}
    atomic(OUT/'CARRIER_SUMMARY.json',vals)
    print(vals['8'])

if __name__=='__main__':
    torch.set_num_threads(2)
    for cohort in PANELS:
        for name in cohort:run(name,torch.device('cuda'))
    score()

