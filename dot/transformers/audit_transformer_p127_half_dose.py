"""Independently verify the matched p127 packet-dose trial and its gate."""
import hashlib
import json
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F
from transformer_e1_scale import ArithmeticTransformer, T, evaluate, handoff, label, savejson, shuffle, split

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    torch.set_num_threads(2)
    base=Path("transformer_runs")
    d=base/"e1_scale_p127_dev_half_dose"
    o=base/"e1_scale_p127_dev_split_wd"
    q=json.loads((d/"manifest.json").read_bytes())
    r=json.loads((d/"result.json").read_bytes())
    assert not r["test_scored"] and q["selection_sha256"]==sha(o/"result.json")
    ref=json.loads((o/"result.json").read_bytes())
    arms=("soft1","soft7","shuffle1","shuffle7","hard")
    expected={f"{root}/g01_{arm}.pt" for root,_ in q["roots"] for arm in arms}
    assert {p.relative_to(d).as_posix() for p in d.rglob("*.pt")}==expected
    assert [[b["root"],b["split"]] for b in r["roots"]]==q["roots"]
    rows=[]
    for b,v in zip(r["roots"],ref["roots"]):
        root,ds=b["root"],b["split"]
        assert (root,ds)==(v["root"],v["split"]) and v["founder_gate"] and set(b["scores"])==set(arms)
        tr,va,_=split(q["p"],ds,q["fraction"])
        pack=handoff(tr,q["p"]);y=label(pack,q["p"])
        assert pack.tolist()==v["packet"]
        models={}
        packet={}
        for k in (1,7):
            f=o/str(root)/f"founder_{k}.pt"
            assert sha(f)==v["founders"][str(k)]["sha256"]
            packet[k]=torch.load(f,map_location="cpu",weights_only=True)["outgoing"]
        for arm in arms:
            f=d/str(root)/f"g01_{arm}.pt"
            h=b["scores"][arm]
            assert sha(f)==h["sha256"]
            z=torch.load(f,map_location="cpu",weights_only=True)
            assert z["config"]==q and z["test"] is None and json.loads(json.dumps(z["history"]))==h["history"] and z["seed"]==root+100003
            k=int(arm[-1]) if arm!="hard" else None
            target=F.one_hot(y,num_classes=q["p"]).float() if k is None else packet[k]
            if arm.startswith("shuffle"):
                target=shuffle(target,y,root+17431)
            assert torch.equal(target,z["incoming"])
            model=ArithmeticTransformer(q["p"],q["d"],4,q["activation"]).eval()
            model.load_state_dict(z["model"])
            with torch.no_grad():
                torch.testing.assert_close((model(pack)/T).softmax(-1),z["outgoing"],rtol=2e-4,atol=1e-6)
            score=evaluate(model,va)
            assert score["correct"]==z["history"][-1]["validation"]["correct"]
            models[arm]=score
        effects=[]
        for k,s in ((1,1),(7,-1)):
            l,c=models[f"soft{k}"],models[f"shuffle{k}"]
            effects.append(dict(mode=k,accuracy=l["accuracy"],
                 accuracy_delta=l["accuracy"]-v["generations"][0][f"soft{k}"]["score"]["accuracy"],
                 spectral=s*(l["spectral"]-c["spectral"]),causal=s*(l["causal"]-c["causal"])))
        rows.append(dict(root=root,arms={a:models[a]["accuracy"] for a in arms}, effects=effects))
    all_effects=[e for b in rows for e in b["effects"]]
    ok=all(b["arms"]["hard"]>=.9 for b in rows) and all(e["accuracy"]>=.9 for e in all_effects) and all(
        mean(e[m] for e in all_effects)>0 for m in ("spectral","causal"))
    savejson(d/"dose_audit.json",dict(models=10,gate_pass=ok,test_scored=False,roots=rows))
    print("gate_pass:",ok,"rows:",rows)

if __name__=="__main__":
    main()

