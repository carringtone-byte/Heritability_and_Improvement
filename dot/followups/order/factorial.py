"""Full 2^4 sequence factorial, separately locked secondary diagnostic."""
import json, math, time
from itertools import product, combinations
import numpy as np
import torch
from order_experiment import ROOT, OUT, PANELS, A, B, model_inputs, Batched, T, MOD, optimize, measure, packet, atomic

HIST=[''.join(x) for x in product('AB',repeat=4)]
SUB=[t for n in range(5) for t in combinations(range(4),n)]
def run(name,device):
    st=time.time()
    d,last,hp,_,tr,te,pool,rank=model_inputs(ROOT/'runs'/name,device)
    branches={(s,k):(j,last['recipes'][j]) for j,(s,k,a) in enumerate(d['labels']) if a=='adaptive'}
    prev={(s,k,h):torch.tensor(hp['teacher_logits'][j],device=device)[r[2]].div(T).softmax(-1) for (s,k),(j,r) in branches.items() for h in HIST}
    rows=[]
    for g in range(1,9):
        keys=[]; probs=[]; recipes=[]; seeds=[]; poolidx=[]; basis=[]
        for (s,k),(j,r) in branches.items():
            idx=r[2]; y=pool[idx].sum(-1)%MOD
            residual=(y[:,None]-torch.arange(MOD,device=device)[None,:])*(2*math.pi/MOD)
            for h in HIST:
                p=packet(prev[s,k,h],y,h[g-1] if g<=4 else '.')
                keys.append((s,k,h));probs.append(p);seeds.append(647435+3137*s+10333*k+5701*g)
                recipes.append((r[0],r[1],[rank[jj] for jj in idx]));poolidx.append(idx)
                basis.append(residual.cos()-(7*residual).cos())
        m=Batched(MOD,seeds,device,'bilinear')
        optimize(m,seeds,recipes,torch.stack(probs),tr,d['steps'],device)
        scores=measure(m,te,torch.ones(len(keys),device=device))
        with torch.no_grad():
            z=m(pool)
            for i,(s,k,h) in enumerate(keys):
                p=z[i,poolidx[i]].div(T).softmax(-1)
                prev[s,k,h]=p
                rows.append(dict(seed=s,k=k,g=g,arm=h,accuracy=scores[i][0],phase=scores[i][2],
                    causal=scores[i][3],packet_moment=float((p*basis[i]).sum(-1).mean())))
    atomic(OUT/f'{name}_walsh.json',dict(rows=rows,elapsed_s=time.time()-st))
    print(name,'done',time.time()-st,flush=True)

def score():
    names0=['causal','phase','accuracy','packet_moment']
    raw=np.empty((3,5,8,len(names0),len(HIST)))
    dif=0
    for m,panel in enumerate(PANELS):
        rows=[r for name in panel for r in json.loads((OUT/f'{name}_walsh.json').read_text())['rows']]
        primary=[r for name in panel for r in json.loads((OUT/f'{name}_order.json').read_text())['rows'] if r['arm'] in (A,B)]
        lookup={(r['seed'],r['k'],r['g'],r['arm']):r for r in rows}
        assert len(rows)==5*2*8*16
        for r in primary:
            z=lookup[r['seed'],r['k'],r['g'],r['arm']]
            dif=max(dif,abs(z['causal']-r['causal']))
        ss=sorted({r['seed'] for r in rows})
        for sj,s in enumerate(ss):
            for gj in range(1,9):
                for mj,key in enumerate(names0):
                    raw[m,sj,gj-1,mj]=[np.mean([lookup[s,k,gj,h][key] for k in (1,7)]) for h in HIST]
    assert dif < 2e-4,dif
    bits=np.array([[1 if c=='A' else -1 for c in h] for h in HIST])
    signs=np.stack([np.prod(bits[:,s],axis=1) for s in SUB])
    coeff=(raw@signs.T)/len(HIST)
    assert np.max(np.abs(coeff@signs-raw))<1e-12
    effect_A=HIST.index(A);effect_B=HIST.index(B)
    arm_diff=(signs[:,effect_A]-signs[:,effect_B])
    by={deg:(coeff[..., [len(s)==deg for s in SUB]]*arm_diff[[len(s)==deg for s in SUB]]).sum(-1) for deg in (1,3)}
    observed=raw[...,effect_A]-raw[...,effect_B]
    assert np.max(np.abs(observed-by[1]-by[3]))<1e-12
    z=np.stack((observed,by[1],by[3]),axis=-1)
    ix=np.random.default_rng(739911).integers(5,size=(3,20000,5))
    bs=z[np.arange(3)[:,None,None],ix].mean(axis=(0,2))
    q=np.quantile(bs,[.025,.975],axis=0);u=z.mean(axis=(0,1))
    summary={str(g+1):{m:{n:[u[g,j,i],*q[:,g,j,i]] for i,n in enumerate(['raw','linear','cubic'])} for j,m in enumerate(names0)} for g in range(8)}
    atomic(OUT/'WALSH_SUMMARY.json',dict(summary=summary,max_primary_causal_discrepancy=dif))
    for g in (4,5,6,7,8):print(g,summary[str(g)]['causal'],flush=True)
    print('packet G8',summary['8']['packet_moment'],flush=True)

if __name__=='__main__':
    torch.set_num_threads(2)
    for panel in PANELS:
        for name in panel:run(name,torch.device('cuda'))
    score()

