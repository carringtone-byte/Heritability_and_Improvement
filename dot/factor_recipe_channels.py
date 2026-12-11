"""Post-selection factorial: weights stay fresh; swap recipe channels separately."""
import argparse,itertools,json
from statistics import mean
from pathlib import Path
import numpy as np
import torch
from run_recipe_rsi import ARMS,BASE,MOD,KEYS,measure,optimize
from run_rsi_v4 import Batched,T

a=argparse.ArgumentParser()
a.add_argument('run',type=Path);a.add_argument('--device',default='cuda')
z=a.parse_args();p=z.run
d=torch.device(z.device);torch.set_num_threads(2)
spec=json.loads((p/'design.json').read_text())
G=spec['gens']; assert G==10
read=lambda j:json.loads((p/f'g{j:02d}.json').read_text())
f0,prev,last=read(0),read(G-1),read(G)
train,test,pool=[spec[k] for k in ('train','test','pool')]
ix={tuple(v):i for i,v in enumerate(train)}
grow=[ix[tuple(v)] for v in pool]
shape=(2,2,2)
recipes=[];targets=[];seeds=[];meta=[];sign=[]
for j,(s,k,arm) in enumerate(spec['labels']):
    if arm!='adaptive':continue
    latest=last['recipes'][j]
    for rep in (0,1,2):
        for hp,pp,live in itertools.product(range(2),repeat=3):
            ii=latest[2] if pp else f0['packet']
            lx=latest[:2] if hp else BASE
            recipes.append((*lx,[grow[x] for x in ii]))
            teacher=prev['teacher_logits'][j] if live else f0['teacher_logits'][j//len(ARMS)]
            targets.append(np.array(teacher)[ii])
            # Shared across all 8 channel swaps and both mode branches, fresh vs original search.
            seeds.append(891023+1259*s+9137*rep)
            meta.append((s,k,rep,hp,pp,live));sign.append(1 if k==1 else -1)
m=Batched(MOD,seeds,d,'bilinear')
probs=(torch.tensor(np.array(targets),dtype=torch.float32,device=d)/T).softmax(-1)
optimize(m,seeds,recipes,probs,torch.tensor(train,device=d),spec['steps'],d)
res=measure(m,torch.tensor(test,device=d),torch.tensor(sign,device=d))
rows=[dict(seed=s,mode=k,rep=r,hparams=h,examples=pp,live=ll,**dict(zip(KEYS,zz))) for (s,k,r,h,pp,ll),zz in zip(meta,res)]
cells={f'{h}{pp}{ll}':{x:mean(r[x] for r in rows if (r['hparams'],r['examples'],r['live'])==(h,pp,ll)) for x in KEYS}
        for h,pp,ll in itertools.product(range(2),repeat=3)}
effects={}
for axis in ('hparams','examples','live'):
    effects[axis]={x:mean(r[x] for r in rows if r[axis])-mean(r[x] for r in rows if not r[axis]) for x in KEYS}
(p/'factorial.json').write_text(json.dumps(dict(rows=rows,cells=cells,effects=effects),indent=2,allow_nan=False))
print(json.dumps(dict(cells=cells,effects=effects)))
