"""Capped E5: a common finite recipe bank of actual mod-31 Transformer fits."""
import argparse
import itertools
import json
import time

import numpy as np
import torch

from transformer_calibration import label, split
from transformer_e1 import D, MODES, P, T, childfit, evaluate, savejson
from transformer_e2_candidate import digest, fit_candidate, model_from
from transformer_e2_recipes import LRS, WDS, Recipe, distinct

ROOT = D / "transformer_runs" / "e5_sixhour_bank"
BLOCKS = [
    ((951127,971143), (952121,972137)),
    ((951151,971159), (952163,972173)),
    ((951187,971191), (952183,972197)),
    ((951203,971213), (952219,972221)),
    ((951241,971257), (952247,972259)),
]
GRID = list(itertools.product((.0021,.0043),(.5,2.),(0,1)))
CFG = dict(d=96, device="cuda", steps=2700, founder_steps=2700, dose=.35,
           fraction=.72, reps=[72181,89209], seconds_cap=125*60)
N = len(GRID)


def context(root, splitseed, mode, device, cfg, folder, create):
    directory = folder / str(root)
    tr, va, te = [x.to(device) for x in split(P, splitseed, cfg["fraction"])]
    y = label(tr,P).tolist()
    ids = [distinct(y,np.random.default_rng(splitseed+d).permutation(len(y))) for d in (0,32149)]
    assert ids[0] != ids[1]
    f = directory / f"k{mode}_founder.pt"
    founder_cfg = dict(d=cfg["d"], steps=cfg["founder_steps"], activation="relu", lr=.003, wd=1.)
    if create:
        directory.mkdir(parents=True, exist_ok=True)
        teacher = childfit(f,founder_cfg,root,tr,va,tr[list(ids[0])],found=mode)
    else:
        teacher = torch.load(f,map_location=device,weights_only=True)
    with torch.no_grad():
        logits = model_from(teacher,cfg["d"],device)(tr)
    return directory, tr, va, te, ids, logits


def run(folder, cfg, blocks, smoke=False):
    folder.mkdir(parents=True,exist_ok=True)
    mf = folder / "manifest.json"
    expected = json.loads(json.dumps(dict(cfg=cfg, blocks=blocks, grid=GRID, smoke=smoke)))
    if mf.exists():
        assert json.loads(mf.read_bytes()) == expected
    else:
        savejson(mf, expected)
    log = folder/"seconds.json"
    times = json.loads(log.read_bytes()) if log.exists() else {}
    for block, (learn, test) in enumerate(blocks):
        planned = [(root, name) for root,s in (learn,test) for k in MODES for name in
                   [f"k{k}_founder.pt"] + [f"k{k}_r{r}_a{i}.pt" for r in range(2) for i in range(N)]]
        pending = sum(not (folder/str(root)/name).is_file() for root,name in planned)
        if not pending:
            continue
        # In the event of a restart between a fit's atomic checkpoint and
        # saving its elapsed time, conservatively charge that fit anyway.
        for current in blocks[:block+1]:
            for root, s in current:
                for f in (folder/str(root)).glob("*.pt"):
                    times.setdefault(f"{root}/{f.name}",28.)
        estimate = max(19.,float(np.quantile(list(times.values()),.85))*1.12) if times else 22.
        if not smoke and sum(times.values())+estimate*pending > cfg["seconds_cap"]:
            print(f"censored E5 before block {block+1}",flush=True)
            break
        for root, sd in (learn,test):
            for k in MODES:
                name = f"k{k}_founder.pt"
                f = folder/str(root)/name
                tick=time.monotonic()
                existed=f.exists()
                directory, tr, va, _, ids, teacher = context(root,sd,k,cfg["device"],cfg,folder,True)
                if not existed:
                    times[f"{root}/{name}"]=time.monotonic()-tick
                    savejson(log,times)
                for r, delta in enumerate(cfg["reps"]):
                    for i,(lr,wd,j) in enumerate(GRID):
                        name=f"k{k}_r{r}_a{i}.pt"
                        f=directory/name
                        if not smoke and not f.exists() and sum(times.values())>=cfg["seconds_cap"]:
                            print("E5 active cap reached; incomplete block not scored",flush=True)
                            return
                        tick=time.monotonic()
                        existed=f.exists()
                        fit_candidate(f,tr,va,teacher,Recipe(LRS.index(lr),WDS.index(wd),ids[j]),
                                      root+delta,cfg["steps"],cfg["d"],cfg["dose"])
                        if not existed:
                            times[f"{root}/{name}"]=time.monotonic()-tick
                            savejson(log,times)
                print(f"E5 block {block+1}: {root} k{k} complete",flush=True)


def bank(folder, smoke=False, open_test=False):
    manifest=json.loads((folder/"manifest.json").read_bytes())
    assert manifest["smoke"]==smoke and manifest["grid"]==json.loads(json.dumps(GRID))
    cfg=manifest["cfg"]
    rows, skipped, hashes = [], [], {}
    for bi,(learn,test) in enumerate(manifest["blocks"]):
        if not all((folder/str(w)/fname).is_file() for w,s in (learn,test) for k in MODES
                   for fname in [f"k{k}_founder.pt"]+[f"k{k}_r{r}_a{i}.pt" for r in range(2) for i in range(N)]):
            skipped.append(bi)
            continue
        for group,(w,s) in zip(("train","assessment"),(learn,test)):
            if not smoke:
                assert (w,s)==BLOCKS[bi][group=="assessment"] and cfg==CFG
            for k in MODES:
                dr,tr,va,te,ids,z=context(w,s,k,"cpu",cfg,folder,False)
                f=dr/f"k{k}_founder.pt"
                hashes[str(f.relative_to(folder))]=digest(f)
                for r,dt in enumerate(cfg["reps"]):
                    for i,(lr,wd,j) in enumerate(GRID):
                        f=dr/f"k{k}_r{r}_a{i}.pt"
                        item=torch.load(f,map_location="cpu",weights_only=True)
                        assert item["spec"]==dict(seed=w+dt, steps=cfg["steps"], width=cfg["d"],
                                                   dose=cfg["dose"], lr_id=LRS.index(lr),
                                                   wd_id=WDS.index(wd),ids=list(ids[j]))
                        assert torch.allclose(item["incoming"],(z[list(ids[j])]/T).softmax(-1),atol=2e-6,rtol=3e-5)
                        m=model_from(item,cfg["d"],"cpu")
                        with torch.no_grad():
                            assert torch.allclose(item["training_logits"],m(tr),atol=6e-4,rtol=3e-5)
                        sha=digest(f)
                        hashes[str(f.relative_to(folder))]=sha
                        row=dict(block=bi, group=group, root=w, split=s, mode=k, replica=r,
                                 recipe=i, sha256=sha, dev=evaluate(m,va))
                        if group=="assessment" and r==1 and open_test:
                            row["test"]=evaluate(m,te)
                        rows.append(row)
    return dict(rows=rows,censored_blocks=skipped,hashes=hashes)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("train","smoke","audit"))
    a=p.parse_args()
    torch.set_num_threads(2)
    if a.stage=="smoke":
        dest=ROOT.with_name("e5_sixhour_smoke")
        run(dest,dict(CFG,d=24,device="cpu",steps=4,founder_steps=4),BLOCKS[:1],True)
        res=bank(dest,smoke=True)
        assert len(res["rows"])==64 and len(res["hashes"])==68
        print("E5 smoke verifies 68 artifacts, no test opened",flush=True)
    elif a.stage=="audit":
        res=bank(ROOT)
        savejson(ROOT/"bank_dev.json",res)
        print(f"E5 verified {len(res['hashes'])} artifacts; no held-out test opened",flush=True)
    else:
        run(ROOT,CFG,BLOCKS)


if __name__=="__main__":
    main()
