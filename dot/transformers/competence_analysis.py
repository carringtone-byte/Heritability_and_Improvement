"""Locked paired inference and finite three-objective Pareto analysis."""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
from competence_updater import bank,save,MODS
D=Path(__file__).resolve().parent
R=D/'results'
COL=('accuracy','ce','causal_nats','packet','spend','joint_success','cost_incl_failure')

def summary(x):
    x=np.asarray(x,dtype=float);seed=np.random.default_rng(470121)
    b=x[seed.integers(0,len(x),(20000,len(x)))].mean(axis=1)
    return [float(np.mean(x)),*map(float,np.quantile(b,[.025,.975]))]

def detail(p,stage,version):
    k=R/f'competence_{stage}_{version}_{p}_scores.json'
    z=json.loads(k.read_bytes())
    rows=z['rows'];I={(r['w'],r['seed'],r['q'],r['arm'],r['g']):r for r in rows}
    assert len(I)==len(rows)
    seeds=sorted(set(k[1] for k in I))
    base={'modulus':p,'n':len(seeds),'scores_sha256':hashlib.sha256(k.read_bytes()).hexdigest()}
    d=[r for r in rows if r['w']==.25 and r['q']==8]
    names=[a for a in ('recursive','fixed_meta','first_order','shuffled_meta','transfer_31') if any(r['arm']==a for r in d)]
    def pairs(q,arm1,g1,arm0,g0,key='updater',w=.25):
        a=[I[w,s,q,arm1,g1][key] for s in seeds]
        b=[I[w,s,q,arm0,g0][key] for s in seeds]
        return np.array(a)-np.array(b)
    base['primary']=summary(pairs(8,'recursive',10,'recursive',0))
    base['baseline_gain']=summary([I[.25,s,8,'recursive',0]['updater'] for s in seeds])
    base['terminal_gain']=summary([I[.25,s,8,'recursive',10]['updater'] for s in seeds])
    base['beats']={a:summary(pairs(8,'recursive',10,a,10)) for a in names[1:]}
    if any(r['arm']=='step_only' for r in d):
        b=['step_only','prior_only','fixed_max_step']
        base['component_gains']={a:summary(pairs(8,a,10,'recursive',0)) for a in b}
        base['component_advantage']={a:summary(pairs(8,'recursive',10,a,10)) for a in b}
    base['probe_scaling']={q:{a:summary(pairs(q,a,10,'recursive',0)) for a in names} for q in [2,4,8,16,32]}
    a=pairs(8,'recursive',10,'recursive',0,'gain_components')
    base['outer_delta']={c:summary(a[:,j]) for j,c in enumerate(COL)}
    base['generation_curve']={g:summary(pairs(8,'recursive',g,'recursive',0)) for g in range(11)}
    base['terminal_policy']={c:summary([I[.25,s,8,'recursive',10]['policy'][j] for s in seeds]) for j,c in enumerate(COL)}
    x,y,_=bank(p,'train');xp,yp,_=bank(p,'test' if stage=='locked' else 'pilot')
    ref=int(y[:,36:,0].mean(0).argmax())+36
    base['competence_reference']={'lexicographic_recipe_index':ref-36,'accuracy':float(np.mean(yp[:,ref,0])),
                                  'causal_nats':float(np.mean(yp[:,ref,2])),
                                  'marker':float(np.mean(yp[:,ref,3]))}
    base['gate']=bool(base['primary'][1]>0 and base['competence_reference']['accuracy']>=.8)
    base['strong_gate']=bool(base['gate'] and min(base['beats'][a][1] for a in ('fixed_meta','shuffled_meta'))>0)
    grid=[]
    for w in sorted(set(r['w'] for r in rows)):
        for a in names:
            if a=='transfer_31':continue # transported updater is evaluated on common stock, not native policy
            for g in (0,10):
                v=np.array([I[w,s,8,a,g]['policy'] for s in seeds]);x={c:np.mean(v[:,j]).item() for j,c in enumerate(COL)}
                grid.append(dict(p=p,w=w,arm=a,g=g,**x))
    coord=np.array([[r['accuracy'],r['causal_nats'],-r['spend']] for r in grid])
    for r,x in zip(grid,coord):
        r['pareto']=bool(not np.any(np.all(coord>=x,axis=1)&np.any(coord>x,axis=1)))
    base['frontier']=grid
    return base

def main(stage,version,ps):
    q=[detail(p,stage,version) for p in ps]
    save(R/f'competence_{stage}_{version}_summary.json',q)
    with (R/f'competence_{stage}_{version}_pareto.csv').open('w',newline='',encoding='utf8') as g:
        w=csv.DictWriter(g,fieldnames=list(q[0]['frontier'][0]));w.writeheader()
        for r in q:w.writerows(r['frontier'])
    for a in q:print({k:a[k] for k in ('modulus','n','primary','beats','competence_reference','gate','strong_gate')},flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=('pilot','locked'));ap.add_argument('--version',default='ridge')
    ap.add_argument('--mod',nargs='+',type=int,default=(31,))
    a=ap.parse_args();main(a.stage,a.version,a.mod)

