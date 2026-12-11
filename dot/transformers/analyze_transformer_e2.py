"""Paired estimates, retention, and crossed-channel effects for E2."""
import argparse
from collections import defaultdict
from itertools import product
import json

import numpy as np

from analyze_transformer_e1 import boot
from transformer_e1 import D, MODES, savejson
from transformer_e2_candidate import digest
from transformer_e2_recipes import ARMS, passes


def analyze(dst, require_locked):
    manifest, search_file, test_file = (dst / f for f in ("manifest.json","search.json","test.json"))
    manifest_data, search, test = map(lambda f: json.loads(f.read_bytes()), (manifest,search_file,test_file))
    roster = {(w,k,a) for w,_ in manifest_data["roots"] for k in MODES for a in ARMS}
    rows = {(r["root"],r["mode"],r["arm"]):r for r in test["roots"]}
    if (set(rows)!=roster or len(rows)!=len(test["roots"]) or test["search_sha256"]!=digest(search_file)):
        raise ValueError("incomplete, duplicate, or incompatible E2 report")
    steps = manifest_data["generations"]
    if require_locked and (steps != 10 or len(manifest_data["roots"]) != 8
                           or manifest_data["factorial_replicates"] != 3):
        raise ValueError("not the locked E2 design")
    verified = {}
    for r in search["roots"]:
        root = dst / str(r["root"])
        checks = [(r["founder_path"],r["founder_sha256"])]
        for rr in r["rounds"]:
            checks.extend(zip(rr["candidate_paths"],rr["candidate_sha256"],strict=True))
        checks.extend((r0["path"],r0["sha256"]) for r0 in r["factorial"])
        for name, h in checks:
            f = root / name
            actual = verified.get(f)
            if actual is None:
                actual = verified[f] = digest(f)
            if actual != h:
                raise ValueError(f"weight hash mismatch: {f}")
    nroots=[w for w,_ in manifest_data["roots"]]
    metrics=("accuracy","spectral","causal")
    def scalar(row, name, k):
        return row[name] * (-1 if k==7 and name!="accuracy" else 1)
    def blocks(arm, g, name):
        return np.array([np.mean([scalar(rows[w,k,arm]["rounds"][g]["score"],name,k) for k in MODES]) for w in nroots])
    series = {a:[{m:boot(blocks(a,g,m),120130+g) for m in metrics} for g in range(steps)] for a in ARMS}
    paired = {a:blocks("adaptive",-1,"accuracy")-blocks(a,-1,"accuracy") for a in ARMS if a!="adaptive"}
    gain=blocks("adaptive",-1,"accuracy")-blocks("adaptive",0,"accuracy")
    retention={a:sum(passes(k,rows[w,k,a]["rounds"][-1]["score"]) for w in nroots for k in MODES) for a in ARMS}
    meets=(len(nroots)==8 and steps==10 and gain.mean()>=.05 and retention["adaptive"]>=12
           and all(paired[a].mean()>=.02 and (paired[a]>0).sum()>=7
                   for a in ("global_random","frozen_search")))
    fac=defaultdict(list)
    for w in nroots:
        for k in MODES:
            f=rows[w,k,"adaptive"]["factorial"]
            for rr in f:
                fac[(w,k,tuple(rr["cell"]))].append(rr["score"])
    cells=list(product(range(2),repeat=3))
    averaged={c:{m:np.array([np.mean([scalar(r,m,k) for k in MODES for r in fac[w,k,c]]) for w in nroots])
                 for m in metrics} for c in cells}
    # Orthogonal contrasts use 4 positive and 4 negative conditions per term.
    terms={}
    names=("hyperparameters","inputs","parent")
    for mask in range(1,8):
        ix=[i for i in range(3) if mask>>i&1]
        terms[" x ".join(names[i] for i in ix)]={
            m:boot(sum((-1)**sum(1-c[i] for i in ix)*averaged[c][m] for c in cells)/4,98013+mask)
            for m in metrics}
    out=dict(locked=require_locked,nroots=len(nroots),verified=len(verified),
             end_to_end_gate=bool(meets),stages=series,g10_retention_counts=retention,
             adaptive_gain=dict(summary=boot(gain,659997),roots=gain.tolist()),
             adaptive_vs_controls={a:dict(summary=boot(v,50951),roots=v.tolist(),
                                           positives=int(sum(v>0))) for a,v in paired.items()},
             factorial={str(c):{m:boot(v,102983) for m,v in d.items()} for c,d in averaged.items()},
             factorial_contrasts=terms)
    savejson(dst/"analysis.json",out)
    print(f"E2: {len(verified)} weight hashes verified; locked={require_locked}; gate={meets}",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["locked","smoke"])
    a=p.parse_args()
    analyze(D/"transformer_runs"/("e2_search_"+a.stage),a.stage=="locked")
