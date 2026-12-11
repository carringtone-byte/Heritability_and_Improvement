"""Exploratory answer-level assays on immutable audited mod-61 G10 weights."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch
from transformer_e1_scale import ARMS, ArithmeticTransformer, basis, label, savejson, split


@torch.no_grad()
def assay(m, x, k):
    p=m.p
    y=label(x,p)
    z=m(x).double()
    n=len(y)
    i=torch.arange(n)
    pred=z.argmax(-1)
    good=pred.eq(y)
    d=(pred-y)%p
    b=basis(k,m.E,p)
    E=torch.cat((m.E[:p]-b@(b.T@m.E[:p]),m.E[p:]))
    pred_ab=m(x,E=E).argmax(-1)
    f=torch.fft.rfft(z)
    just=torch.zeros_like(f)
    just[:,k]=f[:,k]
    harm=torch.fft.irfft(just,n=p)
    resid=z-harm
    competitors=resid.clone()
    competitors[i,y]=-torch.inf
    # An additive sufficient bound for this input, not a universal certificate.
    hi=harm.clone()
    hi[i,y]=-torch.inf
    sufficient=(harm[i,y]-hi.max(dim=1).values >
                competitors.max(dim=1).values-resid[i,y])
    acc=lambda pred:int(pred.eq(y).sum())
    return dict(n=n,clean=acc(pred),embedding_ablated=acc(pred_ab),
                flips=int(pred.ne(pred_ab).sum()), healed=int((~good&pred_ab.eq(y)).sum()),
                output_only=acc(harm.argmax(-1)),output_without=acc(resid.argmax(-1)),
                sufficient_true_label_bound=int(sufficient.sum()),
                errors=Counter(d[~good].tolist()))


def main():
    torch.set_num_threads(2)
    d=Path("transformer_runs/e1_scale_p61_confirm")
    held=json.loads((d/"heldout_test.json").read_bytes())
    r=json.loads((d/"result.json").read_bytes())
    cfg=json.loads((d/"manifest.json").read_bytes())
    assert held["test_scored"] and held["models"]==216 and cfg["p"]==61
    rows={}
    for block,record in zip(held["roots"],r["roots"]):
        seed=block["root"]
        assert seed==record["root"]
        x=split(cfg["p"],block["split"],cfg["fraction"])[2]
        rows[seed]={}
        for a in ARMS:
            fn=d/str(seed)/("g10_"+a+".pt")
            assert hashlib.sha256(fn.read_bytes()).hexdigest()==record["generations"][-1][a]["sha256"]
            s=torch.load(fn,weights_only=True,map_location="cpu")
            m=ArithmeticTransformer(cfg["p"],cfg["d"],4,cfg["activation"]).eval()
            m.load_state_dict(s["model"])
            ks=(1,7) if a=="hard" else (int(a[-1]),)
            aa={k:assay(m,x,k) for k in ks}
            assert all(v["clean"]==block["generations"][-1][a]["correct"] for v in aa.values())
            rows[seed][a]=aa
    savejson(d/"exploratory_g10_answer_level.json",rows)


if __name__=="__main__":
    main()
