"""Terminal, same-parent packet factorization: correct-class mass vs wrong-answer shape."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from run_recipe_rsi import MOD,KEYS,measure,optimize
from run_rsi_v4 import T,Batched,atomic

def run(p):
    d=json.loads((p/'design.json').read_text())
    src=Path('blend_mech/checkpoints')/p.name
    a=torch.load(src/'g09.pt',map_location='cpu',weights_only=True)
    b=torch.load(src/'g10.pt',map_location='cpu',weights_only=True)
    assert a['keys']==b['keys']
    pool=torch.tensor(d['pool'])
    x=torch.tensor(d['train'],device='cuda');te=torch.tensor(d['test'],device='cuda')
    keys=[]; seeds=[]; specs=[]; probs=[]; signs=[]
    match=[]
    for n,(s,k,r,arm) in enumerate(b['keys']):
        slots=b['packetix'][n]; y=pool[slots].sum(-1)%MOD
        px=a['outgoing'][n].div(T).softmax(-1); qx=b['incoming'][n]
        mask=(torch.arange(MOD)[None,:]==y[:,None])
        conf=lambda u:u.masked_fill(~mask,0).sum(-1,keepdim=True)
        def join(hard,soft):
            # Preserve the supplied mass at the correct label, taking only the normalized complement from soft.
            c=conf(hard); r=soft.masked_fill(mask,0); r=r/r.sum(-1,keepdim=True)
            v=torch.where(mask,c,(1-c)*r)
            assert (v.sum(-1)-1).abs().max()<2e-6
            torch.testing.assert_close(conf(v),conf(hard),atol=1e-7,rtol=1e-6)
            return v
        training_seed=16938171+1793*s+4789*r+3889*9+7817
        for spelling,packet in [('live',px),('confidence',join(qx,px)),('shape',join(px,qx)),('blended',qx)]:
            keys.append((s,k,r,arm,spelling)); seeds.append(training_seed)
            specs.append(b['specs'][n]);probs.append(packet); signs.append(1 if k==1 else -1)
            match.append(b['metrics'][n] if spelling=='blended' else None)
    m=Batched(MOD,seeds,'cuda','bilinear')
    optimize(m,seeds,specs,torch.stack(probs).cuda(),x,d['steps'],torch.device('cuda'))
    mvs=measure(m,te,torch.tensor(signs,device='cuda'))
    rr=[];max_ce=0.;bad=0
    for (s,k,r,arm,kind), vals, target in zip(keys,mvs,match):
        rd=dict(zip(KEYS,vals))
        if target is not None:
            max_ce=max(max_ce,abs(rd['ce']-target['ce']))
            bad+=int(abs(rd['accuracy']-target['accuracy'])>1/len(te)+1e-6)
        rr.append(dict(seed=s,k=k,restart=r,arm=arm,condition=kind,**rd))
    assert max_ce<1e-4 and bad==0,(max_ce,bad)
    atomic(Path('blend_mech')/f'{p.name}_packet_splice.json',dict(rows=rr,reproduced_max_ce=max_ce))
    print(p.name,'verified packet-splice controls',len(rr),max_ce,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);d=p.parse_args()
    torch.set_num_threads(2);run(d.run)
