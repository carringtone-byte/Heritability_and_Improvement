"""Secondary diagnostics: transport and accumulated effects under repeated equal-cost updates."""
from pathlib import Path
import numpy as np,json
from controller import D,MODS,SEEDS,TH,Q,load,save,score,apply
def stat(v,boot):
    a=v[np.arange(6)[:,None,None],boot].mean(axis=(0,2))
    return [float(v.mean()),*np.quantile(a,[.025,.975]).tolist()]
E=np.zeros((2,6,5,5,4))
for i,p in enumerate(MODS):
    qs={part:load(p,part)[:2] for part in ('train','adapt','test')}
    d=json.loads((D/'results'/f'lineages_{p}.json').read_text(encoding='utf8'))
    for j,s in enumerate(SEEDS):
        r=next(z for z in d['runs'] if z['seed']==s and z['weight']==.25)
        fs=[np.array(next(q for q in r['trace'] if q['g']==g and q['arm']==a)['phi'])
            for g,a in ((0,'recursive'),(10,'recursive'),(10,'fixed_meta'))]+[None]
        for mode in (0,1):
            rng=np.random.default_rng(663019+p*100003+s*27493)
            x,y=qs['adapt' if mode else 'train'];xt,yt=qs['test' if mode else 'train']
            z=[]
            for trial in range(20):
                stock=rng.normal(0,.20,size=TH)
                policies=[stock.copy() for _ in fs]
                V=rng.permutation(10)
                U=V[:4]
                xx,yy=(xt,yt) if mode else (x[V[4:]],y[V[4:]])
                orig=score(stock,xx,yy,p,.25)[0]
                gains=[]
                for g in range(5):
                    if mode:U=rng.permutation(10)[:4]
                    e=rng.standard_normal((Q,)+TH)
                    for k,f in enumerate(fs):
                        t=policies[k]
                        kappa=score(t+.20*e,x[U],y[U],p,.25)[0]-score(t-.20*e,x[U],y[U],p,.25)[0]
                        policies[k]=t+apply(f,kappa,e,.60,.25)
                    gains.append([float(score(t,xx,yy,p,.25)[0]-orig) for t in policies])
                z.append(gains)
            E[mode,i,j]=np.mean(z,axis=0)
B=np.random.default_rng(194209).integers(5,size=(6,20000,5))
out={}
for mode,key in enumerate(('training_bank_internal','held_out')):
    out[key]={
        str(g+1):{name:stat(E[mode,:,:,g,n],B) for n,name in enumerate(('old','new','externally_trained','fixed'))}
        for g in range(5)}
    for g in range(5):
        out[key][str(g+1)]['new_minus_old']=stat(E[mode,:,:,g,1]-E[mode,:,:,g,0],B)
        out[key][str(g+1)]['new_minus_fixed']=stat(E[mode,:,:,g,1]-E[mode,:,:,g,3],B)
save('multistep_diagnostic.json',out)
print({a:{b:v['new_minus_old'] for b,v in q.items()} for a,q in out.items()})

