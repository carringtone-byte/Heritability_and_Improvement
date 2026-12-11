"""Verify original frozen scores and reconstruct all mod-31 packet targets."""
import json
from pathlib import Path
import torch
from transformer_e1 import ARMS, MODES, P, shuffle
root=Path(__file__).resolve().parent/"transformer_runs/e1_locked"
r=json.loads((root/"result.json").read_bytes())
counts={a:0 for a in ARMS}
for rr in r["roots"]:
    seed=rr["root"]
    d=root/str(seed)
    y=torch.tensor(rr["packet"]).sum(-1)%P
    def ck(stem): return torch.load(d/(stem+".pt"),map_location="cpu",weights_only=True)
    g0={k:ck("founder_"+str(k))["outgoing"] for k in MODES}
    prev={}
    for g in range(1,11):
        for a in ARMS:
            z=ck(f"g{g:02d}_{a}")
            k=int(a[-1]) if a!="hard" else None
            if k is None:
                target=torch.nn.functional.one_hot(y,num_classes=P).float() if g==1 else prev[a]
            else:
                target=g0[k] if g==1 or a.startswith("replay") else prev[a]
                if a.startswith("shuffle"): target=shuffle(target,y,seed+17431*g)
            assert torch.equal(z["incoming"],target),(seed,g,a,"packet")
            assert json.loads(json.dumps(z["test"]))==rr["generations"][g-1][a]["score"],(seed,g,a,"score")
            prev[a]=z["outgoing"]
            counts[a]+=1
assert all(n==50 for n in counts.values())
print(counts)

