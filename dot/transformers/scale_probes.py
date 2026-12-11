"""Secondary assay: vary probe calls on fixed saved update maps and fixed stock policies."""
from pathlib import Path
import numpy as np, json, argparse
from controller import D,MODS,score,apply,load,save,TH,Q,K

def run(p):
    d=json.loads((D/'results'/f'lineages_{p}.json').read_text(encoding='utf8'))
    adapt,test=[load(p,a) for a in ('adapt','test')]
    xa,ya=adapt[:2];xt,yt=test[:2]
    rows=[]
    for r in d['runs']:
        if r['weight']!=.25:continue
        s,w=r['seed'],r['weight']
        rr=np.random.default_rng(63123+p*5371+s*7919)
        other=np.random.default_rng(p*9011+s*773)
        opts={}
        for g,a in ((0,'recursive'),(10,'recursive'),(10,'fixed_meta')):
            q=next(v for v in r['trace'] if v['g']==g and v['arm']==a)
            opts[f'{a}_G{g}']=np.array(q['phi'])
        opts['fixed_reference']=None
        for j in range(12):
            stock=rr.normal(0,.20,size=TH)
            e=rr.standard_normal((Q,)+TH)
            sel=rr.permutation(len(xa))[:4]
            e=np.concatenate((e,other.standard_normal((24,)+TH)),axis=0)
            dif=score(stock+.20*e,xa[sel],ya[sel],p,w)[0]-score(stock-.20*e,xa[sel],ya[sel],p,w)[0]
            baseline,m0=score(stock,xt,yt,p,w)
            for n in (1,2,4,8,16,32):
                for key,f in opts.items():
                    q,m=score(stock+apply(f,dif[:n],e[:n],.60,w),xt,yt,p,w)
                    rows.append(dict(seed=s,trial=j,arm=key,n=n,queries=2*n*4*K,
                                     gain=float(q-baseline),accuracy=float(m[0]),delta_accuracy=float(m[0]-m0[0]),causal=float(m[2]),delta_causal=float(m[2]-m0[2])))
    s=json.loads((D/'results'/f'scores_{p}.json').read_text())
    for z in s['rows']:
        if z['weight']==.25 and z['g']==10 and z['arm']=='recursive':
            a=[r['gain'] for r in rows if r['seed']==z['seed'] and r['arm']=='recursive_G10' and r['n']==8]
            np.testing.assert_allclose(a,z['trial_gains'],atol=1e-12,rtol=0)
    save(f'probe_scaling_{p}.json',dict(p=p,rows=rows))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--mod',nargs='+',type=int,default=MODS)
    for p in a.parse_args().mod:run(p)

