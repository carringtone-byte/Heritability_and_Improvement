"""Independent raw-output checks for both follow-ups; does not import trainers."""
import collections
import itertools
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent

def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
patterns=list(itertools.product((-1,1),repeat=3))
for bits in (-1,1):
    tt=[s for s in patterns if np.prod(s)==bits]
    for projection in [*itertools.combinations(range(3),1),*itertools.combinations(range(3),2)]:
        counts=collections.Counter(tuple(s[i] for i in projection) for s in tt)
        assert len(counts)==2**len(projection) and min(counts.values())==max(counts.values())
assert ''.join('B' if q=='A' else 'A' for q in 'ABBA')=='BAAB'
assert all(np.mean([i for i,x in enumerate('ABBA') if x==q])==np.mean([i for i,x in enumerate('BAAB') if x==q]) for q in 'AB')
orders=list((HERE/'order').glob('*_order.json'))
parities=list((HERE/'parity').glob('raw_*.json'))
ret={}
if len(orders)==6:
    h={}
    for f in orders:
        d=read(f)
        for r in d['rows']:
            key=(r['seed'],r['k'],r['g'],r['arm'])
            assert key not in h
            h[key]=r
        assert d['crossover_identical_weight_max_abs_diff']==0
    def causal(s,k,g,arm):return h[s,k,g,arm]['causal']
    u=[]
    for s in sorted({s for s,k,g,arm in h}):
        perseed=[]
        for k in (1,7):
            for g in (8,):
                raw=causal(s,k,g,'ABBA')-causal(s,k,g,'BAAB')
                rec=sum(causal(s,k,g,a+str(i))-causal(s,k,g,b+str(i)) for i,(a,b) in enumerate(zip('ABBA','BAAB'),1))
                perseed.append([raw,rec,raw-rec])
        u.append(np.mean(perseed,axis=0).tolist())
    assert len(u)==15
    estimate=np.mean(u,axis=0)
    official=read(HERE/'order'/'ORDER_SUMMARY.json')['results']['8']['causal']
    np.testing.assert_allclose(estimate,[official[m][0] for m in ('raw','additive','nonadditive')],atol=1e-10,rtol=0)
    ret['order']={'g8_raw_additive_residual':estimate.tolist(),'verified_seed_blocks':len(u)}
if len(parities)==3:
    split_result={}
    twins_max=0.0
    reference_scores=[]
    for path in parities:
        d=read(path)['result']
        rs=d['rows']
        r={(x['seed'],x['arm'],x['g'],tuple(x['pattern'])):x for x in rs}
        assert len(r)==len(rs)
        for seed in d['seed_blocks']:
            for g in range(1,11):
                for a,b in itertools.product((-1,1),repeat=2):
                    right,left=[r[seed,'source_erased',g,(a,b,c)] for c in (-1,1)]
                    for field in ('held','held_logits','packet','triad','accuracy','ce'):
                        twins_max=max(twins_max,float(np.max(np.abs(np.array(right[field])-np.array(left[field])))))
                        np.testing.assert_allclose(right[field],left[field],atol=1e-6,rtol=0)
        x={}
        for arm in ('live','static','source_erased'):
            sign_agreement=[]
            for seed in d['seed_blocks']:
                for s in patterns:
                    q=r[seed,arm,10,s]
                    assert int(np.prod(s))==q['bit']
                    sign_agreement.append(.5+.5*np.prod(np.sign(q['held']))*q['bit'])
            x[arm]=float(np.mean(sign_agreement))
        split_result[d['split']]=x
        ref=read(path.with_name('ref_'+str(d['split'])+'.json'))['10']
        order=('held','held_logits','packet','triad')
        scores=[]
        for i,seed in enumerate(d['seed_blocks']):
            out=[]
            for j,metric in enumerate(order):
                base=np.array(ref[i][j*3:j*3+3])
                out.append(np.mean([.5+.5*np.prod(np.sign(r[seed,'live',10,s][metric]-base))*np.prod(s) for s in patterns]))
            scores.append(out)
        reference_scores.append(scores)
    ret['parity']={'g10_accuracy_by_split':split_result,'verified_seed_blocks':15,'erased_twins_readout_max_delta':twins_max}
    ref_means=np.array(reference_scores).mean(axis=(0,1))
    np.testing.assert_allclose(ref_means[[0,2,3]],[.4833333333333333,1.,.75],atol=1e-10,rtol=0)
    ret['parity']['exploratory_reference_subtracted_g10']=dict(zip(order,ref_means.tolist()))
assert set(ret)=={'order','parity'}, f'Not all raw artifacts available: {len(orders)} order, {len(parities)} parity'
(HERE/'INDEPENDENT_CHECKS.json').write_text(json.dumps(ret,indent=2),encoding='utf8')
print(json.dumps(ret,indent=2))

