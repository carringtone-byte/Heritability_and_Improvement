"""Dose-matched causal test: equal embedding Frobenius removal, not just full-mode knockout."""
import json, math
from pathlib import Path
from statistics import mean
import torch
from run_recipe_rsi import MOD
from run_rsi_v4 import Batched,modes
def main():
    torch.set_num_threads(2)
    out=[]
    for p in (Path('runs/recipe_mainA'),Path('runs/recipe_mainB')):
        d=json.loads((p/'design.json').read_text());ls=d['labels']
        q=torch.tensor(d['test']); y=q.sum(-1)%MOD
        cp=lambda z:float(-z[0].log_softmax(-1)[torch.arange(len(q)),y].mean())
        with torch.no_grad():
            for g in (1,5,10):
                b=Batched(MOD,[0]*len(ls),'cpu','bilinear')
                b.load_state_dict(torch.load(p/f'g{g:02d}.pt',weights_only=True,map_location='cpu'))
                for i,(s,k,a) in enumerate(ls):
                    if a not in ('adaptive','frozen_search'):continue
                    b1=Batched(MOD,[0],'cpu','bilinear')
                    for u,v in zip(b1.w,b.w):u.copy_(v[i:i+1])
                    E=b1.w[0]; v=E[:,:MOD]
                    keys=(k,8-k,3)
                    pr=[(lambda b:b@(b.T@v))(modes(MOD,h,'cpu')) for h in keys]
                    norm=[float(m.norm()) for m in pr];amount=min(norm)
                    full=cp(b1(q)); scores=[]
                    for factor in (.25,.5,1.):
                        drop=[]
                        for o,n in zip(pr,norm):
                            edit=torch.cat((v-(factor*amount/max(n,1e-12))*o,E[:,MOD:]),dim=1)
                            actual=float((edit-E).norm())
                            assert abs(actual-factor*amount)<1e-5
                            drop.append(cp(b1(q,emb=edit))-full)
                        scores.append(drop)
                    out.append(dict(seed=s,k=k,arm=a,g=g,norm=norm,amount=amount,drops=scores))
    p=Path('mech')/'equal_norm.json'
    p.write_text(json.dumps(out,indent=2))
    for k in (1,7):
        for a in ('adaptive','frozen_search'):
            s=[r for r in out if r['k']==k and r['arm']==a and r['g']==10]
            print(k,a,[round(mean(r['drops'][-1][j] for r in s),4) for j in (0,1,2)])
if __name__=='__main__':main()
