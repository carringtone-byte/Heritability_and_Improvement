"""Matched-root p31 E2 dose development after the failed .05 budget screen."""
from pathlib import Path
import json

import torch

from transformer_calibration import split
from transformer_e1 import P, T, MODES, savejson
from transformer_e2_candidate import digest, fit_candidate, model_from
from transformer_e2_recipes import BASE_LR, BASE_WD, Recipe

DOSES = (.05, .10, .20, .35)
HORIZONS = (1800, 2700)

if __name__ == "__main__":
    torch.set_num_threads(2)
    source = Path("transformer_runs/e2_budget_dev")
    out = Path("transformer_runs/e2_budget_dose_matched")
    prev = json.loads((source / "result.json").read_bytes())
    assert prev["selected_budget"] is None and prev["test_scored"] is False
    assert (prev["seed"], prev["split"]) == (615043, 853201)
    train, dev, _ = split(P, 853201, .72)
    train, dev = train.cuda(), dev.cuda()
    packet = torch.tensor(prev["packet"], device="cuda")
    matches = (train[:, None] == packet[None, :]).all(-1)
    assert torch.equal(matches.sum(0), torch.ones(5, device="cuda"))
    ids = tuple(matches.long().argmax(0).tolist())
    recipe = Recipe(BASE_LR, BASE_WD, ids)
    logits, founder_hashes = {}, {}
    for k in MODES:
        file = source / f"founder_{k}.pt"
        founder_hashes[k] = digest(file)
        assert founder_hashes[k] == prev["observations"][str(k)]["founder_sha256"]
        ckpt = torch.load(file, map_location="cuda", weights_only=True)
        with torch.no_grad():
            logits[k] = model_from(ckpt, 96, "cuda")(train)
            assert torch.allclose((logits[k][list(ids)]/T).softmax(-1),
                                  ckpt["outgoing"], atol=1e-6, rtol=0)
    rows, eligible = [], []
    for h in HORIZONS:
        for dose in DOSES:
            pair = []
            for k in MODES:
                path = out / f"mode{k}_dose{dose:.2f}_step{h}.pt"
                ckpt = fit_candidate(path, train, dev, logits[k], recipe, 715046, h, dose=dose)
                score = ckpt["dev"]
                sign = 1 if k == 1 else -1
                pair.append(dict(mode=k, accuracy=score["accuracy"],
                                 spectral=sign*score["spectral"], causal=sign*score["causal"],
                                 file=path.name, sha256=digest(path)))
            avg = sum(x["accuracy"] for x in pair)/2
            good = .15 <= avg <= .70 and min(
                v for x in pair for v in (x["spectral"], x["causal"])) >= .02
            rows.append(dict(dose=dose, steps=h, pair=pair, avg=avg, gate_pass=good))
            if good:
                eligible.append((h, dose))
            print(h, dose, avg, [(x["spectral"],x["causal"]) for x in pair], good, flush=True)
    savejson(out / "result.json", dict(test_scored=False, matched=True, rows=rows,
                                      selected=min(eligible, default=None),
                                      founder_hashes=founder_hashes))
