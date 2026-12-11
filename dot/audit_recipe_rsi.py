"""Independent test-only evaluation, after all selection checkpoints exist."""
import argparse,json,math
from pathlib import Path
from statistics import mean
import torch
from run_recipe_rsi import MOD,ARMS,KEYS,measure,promote,ALIGN
from run_rsi_v4 import Batched
def run(p):
    z=json.loads((p/'design.json').read_text())
    seeds=z['seeds']; labels=z['labels']; seq=z['gens']; count=len(labels)
    assert {tuple(x) for x in labels}=={(s,k,a) for s in seeds for k in (1,7) for a in ARMS}
    def pairs(k):return {tuple(sorted(x)) for x in z[k]}
    assert len(pairs('train')|pairs('validation')|pairs('test'))==496
    assert sum(len(pairs(k)) for k in ('train','validation','test'))==496
    t=torch.tensor(z['test'])
    torch.set_num_threads(2)
    out=[]; hashes=set()
    for g in range(1,seq+1):
        f=p/f'g{g:02d}'; x=json.loads(f.with_suffix('.json').read_text())
        assert x['g']==g and len(x['validation_cand'])==2*count and len(x['choices'])==count
        assert x['steps']==z['steps']
        hs=tuple(x['initial_hash']);assert hs not in hashes;hashes.add(hs)
        assert len(x['candidate_train_indices'])==2*count
        for j,(_,_,arm) in enumerate(labels):
            idx=x['choices'][j]
            assert idx==(0 if arm=='fixed' else promote(*x['validation_cand'][2*j:2*j+2]))
            for _,_,ids in x['candidate_train_indices'][2*j:2*j+2]:
                assert len({sum(z['train'][i])%MOD for i in ids})==5
        m=Batched(MOD,[0]*count,'cpu','bilinear')
        m.load_state_dict(torch.load(f.with_suffix('.pt'),weights_only=True,map_location='cpu'))
        zz=measure(m,t,torch.tensor([1 if k==1 else -1 for _,k,_ in labels]))
        result={a:[] for a in ARMS}
        for j,(s,k,a) in enumerate(labels):
            result[a].append(dict(seed=s,mode=k,**dict(zip(KEYS,zz[j])),
                                  val=x['validation_cand'][2*j+x['choices'][j]],promotion=x['choices'][j],recipe=x['recipes'][j]))
        out.append(dict(g=g,arms=result))
    def stat(r):return {k:mean(x[k] for x in r) for k in KEYS}|{
         'gate_rate':mean(x['phase']>=ALIGN and x['causal']>=ALIGN for x in r),
         'promotions':sum(x['promotion'] for x in r)}
    agg=[{'g':s['g'],**{a:stat(s['arms'][a]) for a in ARMS}} for s in out]
    def paired(g,a,b,k):
        A,B=[out[g-1]['arms'][x] for x in [a,b]]
        return [mean(u[k]-v[k] for u,v in zip(A,B) if u['seed']==s) for s in seeds]
    def exact_p(x):
        nz=[v for v in x if abs(v)>1e-8];m=len(nz);n=sum(v>0 for v in nz)
        return min(1.,2*sum(math.comb(m,j) for j in range(min(n,m-n)+1))/2**m)
    scores={}
    for a in ARMS:
        q=agg[-1][a]; first=agg[0][a]
        scores[a]=dict(gain=q['accuracy']-first['accuracy'],end=q,paired_vs_adaptive={k:paired(seq,'adaptive',a,k) for k in ('accuracy','phase','causal')})
    mc={a:{'mean':mean(scores[a]['paired_vs_adaptive']['accuracy']),
           'sign_p':exact_p(scores[a]['paired_vs_adaptive']['accuracy'])} for a in ARMS if a!='adaptive'}
    clips=out[-1]['arms']['adaptive']; first=out[0]['arms']['adaptive']
    trend=[mean(q['accuracy']-r['accuracy'] for q,r in zip(clips,first) if q['seed']==i) for i in seeds]
    result=dict(gens=seq,seeds=seeds,steps=z['steps'],train=len(z['train']),validation=len(z['validation']),test=len(z['test']),
                aggregation=agg,g1_to_end_adaptive_by_seed=trend,end=scores,paired_test_contrasts=mc,series=out)
    (p/'test_audit.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    lines=['# Fixed-budget teaching-recipe comparison','','| Generation | Adaptive | Local random | Global random | Frozen search | Fixed |',
           '|---|---:|---:|---:|---:|---:|']
    lines+=['| '+str(x['g'])+' | '+' | '.join(f"{x[a]['accuracy']:.1%}" for a in ARMS)+' |' for x in agg]
    lines+=['','All accuracy results above use the untouched grouped test split. See test_audit.json for seed-level signed alignment and ablation results.']
    (p/'TABLE.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(last=agg[-1],first=agg[0],diff=mc,adaptive_change=trend)))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);run(p.parse_args().run)
