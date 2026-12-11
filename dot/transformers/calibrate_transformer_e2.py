"""Development-only budget calibration for Transformer recipe search."""
import argparse
import hashlib
from pathlib import Path

import torch
import torch.nn.functional as F

from transformer_calibration import ArithmeticTransformer, split, label
from transformer_e1 import P, MODES, T, childfit, evaluate, handoff, savejson, savept

ROOT = Path(__file__).resolve().parent / "transformer_runs"
HORIZONS = (100, 300, 900, 2700)


def fit_budget(train, validation, target, ids, seeded, budgets, on_budget, d=96):
    """Fixed LR trajectory; observe but don't tune at each budget."""
    torch.manual_seed(seeded)
    m = ArithmeticTransformer(P, d, 4, "relu").to(train.device)
    opt = torch.optim.AdamW(m.parameters(), lr=.003, weight_decay=1, fused=train.is_cuda)
    y = label(train, P)
    for step in range(1, max(budgets) + 1):
        opt.zero_grad(set_to_none=True)
        logits = m(train)
        ls = -T*T*(target * F.log_softmax(logits[ids]/T, -1)).sum(-1).mean()
        (F.cross_entropy(logits, y) + .05*ls).backward()
        opt.step()
        if step in budgets:
            on_budget(step, m.state_dict(), evaluate(m, validation))


def run(smoke=False):
    torch.set_num_threads(2)
    name = "e2_budget_smoke" if smoke else "e2_budget_dev"
    dst = ROOT / name
    dst.mkdir(exist_ok=True, parents=True)
    dev = "cpu" if smoke else "cuda"
    cfg = dict(d=32 if smoke else 96, activation="relu", steps=4 if smoke else 9000,
               lr=.003, wd=1, packet_weight=.05)
    horizons = (2, 4) if smoke else HORIZONS
    weights, splitkey = 615043, 853201
    train, validation, _ = split(P, splitkey, .72)
    train, validation = train.to(dev), validation.to(dev)
    packet = handoff(train)
    ids = (train[:, None, :] == packet[None, :, :]).all(-1).long().argmax(0)
    assert torch.equal(packet, train[ids])
    rows = {}
    for mode in MODES:
        f = dst / f"founder_{mode}.pt"
        ancestor = childfit(f, cfg, weights, train, validation, packet, found=mode)
        rows[str(mode)] = dict(founder=ancestor["history"][-1]["validation"],
                               founder_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                               budgets={})
        del ancestor["model"]

        def on_budget(s, state, metrics):
            p = dst / f"mode{mode}_step{s}.pt"
            savept(p, dict(model=state, seed=weights+100003, steps=s,
                           packet=packet, teacher_mode=mode))
            rows[str(mode)]["budgets"][s] = dict(score=metrics,
                                                  sha256=hashlib.sha256(p.read_bytes()).hexdigest())

        fit_budget(train, validation, ancestor["outgoing"], ids, weights+100003,
                   horizons, on_budget, cfg["d"])

    eligible = []
    for h in horizons:
        a, b = [rows[str(m)]["budgets"][h]["score"] for m in MODES]
        if (.15 <= (a["accuracy"]+b["accuracy"])/2 <= .70
                and min(a["spectral"], a["causal"],-b["spectral"],-b["causal"]) >= .02):
            eligible.append(h)
    result = dict(smoke=smoke, seed=weights, split=splitkey, packet=packet.tolist(),
                  arithmetic_only_calibration=False, test_scored=False, observations=rows,
                  selected_budget=min(eligible, default=None))
    savejson(dst / "result.json", result)
    print(name, "selected budget:", result["selected_budget"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args().smoke)
