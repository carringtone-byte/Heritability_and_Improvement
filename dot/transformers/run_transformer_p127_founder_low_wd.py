"""Paired founder-only decay diagnostic (mode-7 collapse at mod 127)."""
import hashlib
import json
from pathlib import Path

import torch

from transformer_e1_scale import childfit, handoff, savejson, split

def main():
    torch.set_num_threads(2)
    old=Path("transformer_runs/e1_scale_p127_dev_12k")
    d=Path("transformer_runs/e1_scale_p127_founder_dev_low_wd")
    q=json.loads(Path("transformer_p127_founder_low_wd_lock.json").read_bytes())
    assert hashlib.sha256((old/"result.json").read_bytes()).hexdigest()==q["selection_sha256"]
    assert json.loads((old/"provenance_audit.json").read_bytes())["models"]==18
    d.mkdir(exist_ok=True)
    savejson(d/"manifest.json",q)
    results=[]
    for root,ds in q["roots"]:
        dest=d/str(root);dest.mkdir(exist_ok=True)
        tr,va,_=split(q["p"],ds,q["fraction"])
        tr,va=tr.to(q["device"]),va.to(q["device"])
        packet=handoff(tr,q["p"])
        founders={}
        for k in (1,7):
            target=dest/f"founder_{k}.pt"
            x=childfit(target,q,root,tr,va,packet,found=k)
            assert x["test"] is None
            founders[k]=dict(history=x["history"],sha256=hashlib.sha256(target.read_bytes()).hexdigest())
        scores=[founders[k]["history"][-1]["validation"] for k in (1,7)]
        acc=[s["accuracy"] for s in scores]
        passed=min(acc)>=.9 and max(acc)-min(acc)<=.05 and all(
            sign*s[m]>0 for sign,s in zip((1,-1),scores) for m in ("spectral","causal")
        )
        results.append(dict(root=root,split=ds,founders=founders,founder_gate=passed))
    savejson(d/"result.json",dict(test_scored=False,roots=results))

if __name__=="__main__":
    main()
