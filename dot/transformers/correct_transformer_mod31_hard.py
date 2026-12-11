"""Rerun only the mod-31 hard-label arm, preserving the original locked run."""
from pathlib import Path
import hashlib,json
import torch
import torch.nn.functional as F
from transformer_calibration import split,label
from transformer_e1 import D,P,handoff,childfit,savejson

torch.set_num_threads(2)
cfg=json.loads((D/'transformer_e1_lock.json').read_bytes())
src=D/'transformer_runs/e1_locked'
assert cfg==json.loads((src/'manifest.json').read_bytes())
out=D/'transformer_runs/e1_mod31_hard_correction'
out.mkdir(exist_ok=True)
result=[]
for seed,ds in cfg['roots']:
    dst=out/str(seed)
    dst.mkdir(exist_ok=True)
    tr,va,te=[x.to(cfg['device']) for x in split(P,ds,cfg['fraction'])]
    packet=handoff(tr)
    target=F.one_hot(label(packet,P),num_classes=P).float()
    row=[]
    for g in range(1,cfg['generations']+1):
        f=(src if g==1 else out)/str(seed)/f'g{g:02d}_hard.pt'
        if g==1:
            assert f.exists()
        z=childfit(f,cfg,seed+100003*g,tr,va,packet,target=target,test=te)
        assert torch.equal(z['incoming'],target)
        row.append(dict(g=g,score=z['test'],sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                        checkpoint=str(f.relative_to(D).as_posix())))
    result.append(dict(root=seed,split=ds,generations=row))
    savejson(out/'partial.json',dict(roots=result))
savejson(out/'result.json',dict(roots=result))
print('Verified 50 one-hot hard checkpoints (5 original G1, 45 corrected).',flush=True)

