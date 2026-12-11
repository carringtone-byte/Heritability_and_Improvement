"""Matched G1 dose diagnostic: preserve the source founder tensors and all controls."""
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformer_e1_scale import childfit, handoff, label, savejson, shuffle, split

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    torch.set_num_threads(2)
    origin=Path("transformer_runs/e1_scale_p127_dev_split_wd")
    dest=Path("transformer_runs/e1_scale_p127_dev_half_dose")
    q=json.loads(Path("transformer_p127_half_dose_lock.json").read_bytes())
    assert sha(origin/"result.json")==q["selection_sha256"]
    assert json.loads((origin/"provenance_audit.json").read_bytes())["models"]==18
    old=json.loads((origin/"result.json").read_bytes())
    dest.mkdir(exist_ok=True)
    if (dest/"manifest.json").exists():
        assert json.loads((dest/"manifest.json").read_bytes())==q
    else:
        savejson(dest/"manifest.json",q)
    rows=[]
    for root,ds in q["roots"]:
        row=next(x for x in old["roots"] if x["root"]==root)
        run_dir=dest/str(root);run_dir.mkdir(exist_ok=True)
        tr,va,_=split(q["p"],ds,q["fraction"])
        tr,va=tr.to(q["device"]),va.to(q["device"])
        pack=handoff(tr,q["p"])
        assert pack.tolist()==row["packet"]
        y=label(pack,q["p"])
        packet={}
        for k in (1,7):
            f=origin/str(root)/f"founder_{k}.pt"
            assert sha(f)==row["founders"][str(k)]["sha256"]
            packet[k]=torch.load(f,weights_only=True,map_location=tr.device)["outgoing"]
        scores={}
        for a in ("soft1","soft7","shuffle1","shuffle7","hard"):
            k=int(a[-1]) if a!="hard" else None
            teacher=(F.one_hot(y,num_classes=q["p"]).float() if k is None else packet[k])
            if a.startswith("shuffle"):
                teacher=shuffle(teacher,y,root+17431)
            f=run_dir/f"g01_{a}.pt"
            x=childfit(f,q,root+100003,tr,va,pack,target=teacher)
            assert x["test"] is None and torch.equal(x["incoming"],teacher)
            scores[a]={"history":x["history"],"sha256":sha(f)}
        rows.append(dict(root=root,split=ds,scores=scores))
    savejson(dest/"result.json",dict(test_scored=False,roots=rows))

if __name__=="__main__":
    main()
