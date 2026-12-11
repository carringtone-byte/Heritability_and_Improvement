"""Fresh-block validation of one selected p31 E2 development recipe."""
from pathlib import Path
import json

import torch

from transformer_calibration import split
from transformer_e1 import MODES, P, T, childfit, handoff, savejson
from transformer_e2_candidate import digest, fit_candidate, model_from
from transformer_e2_recipes import BASE_LR, BASE_WD, Recipe

ROOTS = ((915137, 965141), (915157, 965173))
STEPS, DOSE = 2700, .35
FOUNDER_CFG = dict(d=96, activation="relu", steps=9000, lr=.003, wd=1, packet_weight=.05)

if __name__ == "__main__":
    torch.set_num_threads(2)
    source = Path("transformer_runs/e2_budget_dose_matched")
    selected = json.loads((source / "result.json").read_bytes())
    assert selected["selected"] == [STEPS, DOSE] and selected["test_scored"] is False
    files = [r for row in selected["rows"] for r in row["pair"]]
    assert len(files) == len({r["file"] for r in files}) == 16
    assert {r["file"] for r in files} == {x.name for x in source.glob("*.pt")}
    assert all(digest(source / r["file"]) == r["sha256"] for r in files)
    out = Path("transformer_runs/e2_budget_dose_independent")
    roots = []
    for seed, ss in ROOTS:
        dst = out / str(seed)
        dst.mkdir(exist_ok=True, parents=True)
        train, dev, _ = split(P, ss, .72)
        train, dev = train.cuda(), dev.cuda()
        packet = handoff(train)
        matches = (train[:, None] == packet[None, :]).all(-1)
        assert torch.equal(matches.sum(0), torch.ones(5, device="cuda"))
        ids = tuple(matches.long().argmax(0).tolist())
        recipe = Recipe(BASE_LR, BASE_WD, ids)
        pair = []
        for k in MODES:
            f = dst / f"founder_{k}.pt"
            teacher = childfit(f, FOUNDER_CFG, seed, train, dev, packet, found=k)
            with torch.no_grad():
                logits = model_from(teacher, 96, "cuda")(train)
                assert torch.allclose((logits[list(ids)]/T).softmax(-1),
                                      teacher["outgoing"], atol=1e-6, rtol=0)
            path = dst / f"mode{k}_fixed.pt"
            child = fit_candidate(path, train, dev, logits, recipe, seed+100003, STEPS, dose=DOSE)
            sign = 1 if k == 1 else -1
            fdev, cdev = teacher["history"][-1]["validation"], child["dev"]
            pair.append(dict(mode=k, founder_accuracy=fdev["accuracy"],
                             founder_spectral=sign*fdev["spectral"],
                             founder_causal=sign*fdev["causal"],
                             founder_sha256=digest(f), child_sha256=digest(path),
                             accuracy=cdev["accuracy"], spectral=sign*cdev["spectral"],
                             causal=sign*cdev["causal"]))
        avg = sum(r["accuracy"] for r in pair)/2
        ok = (.15 <= avg <= .70 and
              all(min(r["spectral"], r["causal"]) >= .02 and
                  r["founder_accuracy"] >= .90 and
                  min(r["founder_spectral"], r["founder_causal"]) > 0 for r in pair))
        roots.append(dict(seed=seed, split=ss, pair=pair, mean_accuracy=avg, gate=ok))
        print(seed, avg, ok, pair, flush=True)
    savejson(out/"result.json", dict(roots=roots, dose=DOSE, steps=STEPS,
                                     gate=all(r["gate"] for r in roots), test_scored=False))
