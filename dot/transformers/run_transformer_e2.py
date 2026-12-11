"""E2 lineage search. Real fits need a separate, reviewed lock manifest."""
import argparse
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path

import torch

from transformer_calibration import label, split
from transformer_e1 import P, MODES, childfit, evaluate, savejson
from transformer_e2_candidate import digest, fit_candidate, model_from
from transformer_e2_recipes import ARMS, BASE_LR, BASE_WD, LRS, WDS, Recipe, distinct, passes, promote, propose

D = Path(__file__).resolve().parent


def train_run(dst, cfg):
    torch.set_num_threads(2)
    dst.mkdir(parents=True, exist_ok=True)
    manifest = dst / "manifest.json"
    if manifest.is_file():
        if json.loads(manifest.read_bytes()) != cfg:
            raise ValueError("run config differs from existing manifest")
    else:
        savejson(manifest, cfg)
    out = []
    for weight, splitkey in cfg["roots"]:
        base_path = dst / str(weight)
        base_path.mkdir(exist_ok=True)
        tr, va, _ = split(P, splitkey, .72)
        tr, va = tr.to(cfg["device"]), va.to(cfg["device"])
        sums = label(tr, P).tolist()
        base = Recipe(BASE_LR, BASE_WD, distinct(sums, range(len(tr))))
        for mode in MODES:
            f = base_path / f"founder_{mode}.pt"
            fc = dict(d=cfg["d"], activation="relu", steps=cfg["founder_steps"],
                      lr=LRS[BASE_LR], wd=WDS[BASE_WD])
            founder = childfit(f, fc, weight, tr, va, tr[list(base.ids)], found=mode)
            with torch.no_grad():
                g0 = model_from(founder, cfg["d"], tr.device)(tr)
            for arm in ARMS:
                recipe, live, trajectory, g9 = base, g0, [], None
                for g in range(1, cfg["generations"]+1):
                    teacher = g0 if arm in ("fixed","frozen_search") else live
                    challenger, misses = propose(arm, recipe, sums, g, weight+66601*g,
                                                  teacher.detach().cpu().numpy())
                    paths, candidates = [], []
                    for slot, candidate in enumerate((recipe, challenger)):
                        p = base_path / f"m{mode}_{arm}_g{g:02d}_c{slot}.pt"
                        paths.append(p)
                        child = fit_candidate(p, tr, va, teacher, candidate,
                                              weight+100003*g+25013*slot,
                                              cfg["steps"], cfg["d"], cfg["dose"])
                        candidates.append(child)
                    a, b = [child["dev"] for child in candidates]
                    winner = promote(arm, mode, a, b)
                    if g == cfg["generations"]:
                        g9 = live
                    recipe = challenger if winner else recipe
                    live = candidates[winner]["training_logits"]
                    trajectory.append(dict(g=g,winner=winner, fallback_rows=misses,
                                           neither_passes=not any(passes(mode,x) for x in (a,b)),
                                           candidate_paths=[p.name for p in paths],
                                           candidate_sha256=[digest(p) for p in paths],
                                           candidates=[a,b], chosen_recipe=asdict(recipe)))
                fac = []
                if arm == "adaptive":
                    for lrwd, packet, source in product(range(2), repeat=3):
                        hp = recipe if lrwd else base
                        mix = Recipe(hp.lr, hp.wd, recipe.ids if packet else base.ids)
                        for rep in range(cfg["factorial_replicates"]):
                            p = base_path / f"m{mode}_factor_{lrwd}{packet}{source}_r{rep}.pt"
                            fit_candidate(p,tr,va,g9 if source else g0,mix,
                                          weight+5098151+32117*rep,cfg["steps"],cfg["d"],cfg["dose"])
                            fac.append(dict(cell=[lrwd,packet,source],rep=rep,path=p.name,sha256=digest(p)))
                out.append(dict(root=weight,split=splitkey,mode=mode,arm=arm,
                                founder_path=f.name, founder_sha256=digest(f),
                                rounds=trajectory,factorial=fac))
                print(weight, mode, arm, "complete", len(trajectory), len(fac), flush=True)
    savejson(dst/"search.json",dict(test_scored=False,lr_grid=LRS,wd_grid=WDS,roots=out))


def verify_roster(dst, cfg, data):
    """Refuse test evaluation before every predeclared fit is present and valid."""
    want = {(w, k, m, a) for w, k in cfg["roots"] for m in MODES for a in ARMS}
    got = [(r["root"], r["split"], r["mode"], r["arm"]) for r in data["roots"]]
    if data["test_scored"] is not False or set(got) != want or len(got) != len(want):
        raise ValueError("incomplete or duplicate lineage roster")
    verified = {}
    for r in data["roots"]:
        mode, arm = r["mode"], r["arm"]
        root = dst / str(r["root"])
        if r["founder_path"] != f"founder_{mode}.pt":
            raise ValueError("unexpected founder path")
        checks = [(r["founder_path"], r["founder_sha256"])]
        if len(r["rounds"]) != cfg["generations"]:
            raise ValueError("incomplete rounds")
        for g, row in enumerate(r["rounds"], 1):
            names = [f"m{mode}_{arm}_g{g:02d}_c{s}.pt" for s in range(2)]
            if row["g"] != g or row["winner"] not in (0,1) or row["candidate_paths"] != names:
                raise ValueError("unexpected round order, winner or paths")
            checks.extend(zip(names, row["candidate_sha256"], strict=True))
        factors = [(tuple(f["cell"]), f["rep"]) for f in r["factorial"]]
        need = {(c, rep) for c in product(range(2), repeat=3)
                for rep in range(cfg["factorial_replicates"])} if arm == "adaptive" else set()
        if set(factors) != need or len(factors) != len(need):
            raise ValueError("incomplete or duplicate factorial roster")
        for f in r["factorial"]:
            cell = "".join(map(str, f["cell"]))
            if f["path"] != f"m{mode}_factor_{cell}_r{f['rep']}.pt":
                raise ValueError("unexpected factorial path")
            checks.append((f["path"], f["sha256"]))
        for name, expected in checks:
            path = root / name
            if path not in verified:
                verified[path] = digest(path)
            if verified[path] != expected:
                raise ValueError(f"digest mismatch: {path}")
    expected = (len(cfg["roots"]) * len(MODES)
                * (1 + len(ARMS)*cfg["generations"]*2 + 8*cfg["factorial_replicates"]))
    if len(verified) != expected:
        raise ValueError("incorrect unique fit count")
    return expected


def audit(dst):
    """Evaluate selected and factorial states only after the full roster closes."""
    src = dst/"search.json"
    data = json.loads(src.read_bytes())
    cfg = json.loads((dst/"manifest.json").read_bytes())
    verified = verify_roster(dst, cfg, data)
    result = []
    for r in data["roots"]:
        _, _, te = split(P, r["split"], .72)
        rp = dst / str(r["root"])
        pick = [dict(path=x["candidate_paths"][x["winner"]],
                     sha256=x["candidate_sha256"][x["winner"]],g=x["g"]) for x in r["rounds"]]
        for row in pick + r["factorial"]:
            f = rp / row["path"]
            if digest(f) != row["sha256"]:
                raise ValueError(f"digest mismatch {f.name}")
            state = torch.load(f,map_location="cpu",weights_only=True)
            row["score"] = evaluate(model_from(state,cfg["d"],te.device),te,full=True)
        result.append(dict(root=r["root"],split=r["split"],mode=r["mode"],arm=r["arm"],
                           rounds=pick,factorial=r["factorial"]))
    savejson(dst/"test.json",dict(search_sha256=digest(src),checkpoints_verified=verified,roots=result))


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("smoke","locked","audit"))
    args=ap.parse_args()
    if args.stage=="smoke":
        dst=D/"transformer_runs"/"e2_search_smoke"
        train_run(dst,dict(roots=[[719033,861029]],device="cpu",d=32,founder_steps=4,
                           steps=2,dose=.05,generations=2,factorial_replicates=1))
        audit(dst)
    elif args.stage=="locked":
        cfg=json.loads((D/"transformer_e2_lock.json").read_bytes())
        train_run(D/"transformer_runs"/"e2_search_locked",cfg)
    else:
        audit(D/"transformer_runs"/"e2_search_locked")
