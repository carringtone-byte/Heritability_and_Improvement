"""Capped E3: paired interventions on the existing mod-31 stock, fresh child weights."""
import argparse
import json
import math
import time

import torch
import torch.nn.functional as F

from transformer_calibration import ArithmeticTransformer, label, split
from transformer_e1 import D, P, T, MODES, basis, childfit, evaluate, handoff, savejson, shuffle
from transformer_e2_candidate import digest

BASE = D / "transformer_runs"
STOCK = BASE / "e1_locked"
DEST = BASE / "e3_sixhour"
ARMS = ("live_00", "live_10", "live_30", "live_50", "live_70", "live_100",
        "shuffled_live", "opposite_founder", "withdrawal",
        "withdrawal_then_live", "withdrawal_then_repair", "withdrawal_then_shuffle")
ROSTER = json.loads((D / "transformer_e1_lock.json").read_bytes())
ROOTS = ROSTER["roots"][:3]
FULL_BLOCK = len(ARMS) * len(MODES)
CAP = 95 * 60


def get(path, device):
    return torch.load(path, map_location=device, weights_only=True)


def targets(root, mode, packet, device):
    where = STOCK / str(root)
    source = {n: where / (n + ".pt") for n in (
        f"founder_{mode}", f"founder_{8-mode}", f"g10_soft{mode}")}
    founder, opposite, live = (get(q, device)["outgoing"] for q in source.values())
    y = label(packet, P)
    seed = root + 81391
    assert all(q.shape == (5, P) and torch.allclose(q.sum(-1), torch.ones_like(q[:, 0]))
               for q in (founder, opposite, live))
    arms = {f"live_{f:02d}": (1-f/100)*founder + (f/100)*live
            for f in (0, 10, 30, 50, 70, 100)}
    arms.update(shuffled_live=shuffle(live, y, seed), opposite_founder=opposite,
                withdrawal=F.one_hot(y, P).float())
    return arms, {str(q.relative_to(BASE)): digest(q) for q in source.values()}


def second_stage(targets, drop, packet, root):
    y = label(packet, P)
    return {
        # Post-withdrawal continuation, founder repair, and shuffled repair
        # have the same seed, same examples, same dose and same compute.
        "withdrawal_then_live": drop,
        "withdrawal_then_repair": .5*drop + .5*targets["live_00"],
        "withdrawal_then_shuffle": .5*drop + .5*shuffle(targets["live_00"], y, root+91391),
    }


def train(dest, roots, cfg, smoke=False):
    manifest = dict(roots=roots, cfg=cfg, arms=list(ARMS), cap_seconds=CAP,
                    base_config=digest(D / "transformer_e1_lock.json"),
                    scope="existing mod31 E1 stock; three ordered paired blocks")
    dest.mkdir(parents=True, exist_ok=True)
    mf = dest / "manifest.json"
    if mf.exists():
        assert manifest == json.loads(mf.read_bytes())
    else:
        savejson(mf, manifest)
    tf = dest / "times.json"
    times = json.loads(tf.read_bytes()) if tf.exists() else {}
    for index, (root, split_seed) in enumerate(roots):
        directory = dest / str(root)
        directory.mkdir(exist_ok=True)
        pending = FULL_BLOCK - sum((directory / f"k{k}_{arm}.pt").is_file()
                                   for k in MODES for arm in ARMS)
        if not pending:
            continue
        # Project a complete paired block before starting it; reserve a
        # conservative per-fit allowance for hardware variation.
        rates = sorted(times.values())
        estimate = max(65.0, rates[math.ceil(.9*len(rates))-1]*1.15) if rates else 75.
        if not smoke and sum(times.values()) + pending * estimate > CAP:
            print(f"censored before block {root}: {pending} fits do not fit in cap", flush=True)
            break
        tr, dev, _ = [x.to(cfg["device"]) for x in split(P, split_seed, cfg["fraction"])]
        packet = handoff(tr)
        for k in MODES:
            a, sources = targets(root, k, packet, tr.device)
            fp = directory / f"k{k}_sources.json"
            if fp.exists():
                assert json.loads(fp.read_bytes()) == sources
            else:
                savejson(fp, sources)
            for arm in ARMS:
                f = directory / f"k{k}_{arm}.pt"
                if f.is_file():
                    # Replays provenance even when restarting from a partial block.
                    v = childfit(f, cfg, root + (321007 if arm.startswith("withdrawal_then_") else 221003),
                                 tr, dev, packet, target=a[arm])
                else:
                    if not smoke and sum(times.values()) >= CAP:
                        print("active cap reached; incomplete block not scored", flush=True)
                        return
                    tick = time.monotonic()
                    v = childfit(f, cfg, root + (321007 if arm.startswith("withdrawal_then_") else 221003),
                                 tr, dev, packet, target=a[arm])
                    times[f"{root}/{f.name}"] = time.monotonic()-tick
                    savejson(tf, times)
                if arm == "withdrawal":
                    a.update(second_stage(a, v["outgoing"], packet, root))
        print(f"complete paired E3 block {index+1}/{len(roots)}", flush=True)


@torch.no_grad()
def phase_probe(model, x, k):
    """Rotate the token mode by one operand unit; ideal response shifts +2."""
    e = model.E.clone()
    b = basis(k, e)
    component = b@(b.T@e[:P])
    e[:P] += component.roll(-1, 0)-component
    y = label(x, P)
    z = model(x, E=e)
    winner = z.argmax(-1)
    zout = model(x)
    yhat = zout.argmax(-1)
    return dict(target_plus_two=float((winner == (y+2)%P).float().mean()),
                prediction_plus_two=float((winner == (yhat+2)%P).float().mean()),
                stayed=float((winner == yhat).float().mean()))


def audit(dest):
    manifest = json.loads((dest / "manifest.json").read_bytes())
    cfg = manifest["cfg"]
    if dest != DEST or manifest["roots"] != ROOTS or cfg["steps"] != ROSTER["steps"]:
        raise ValueError("locked audit cannot score smoke or altered roster")
    assert manifest["base_config"] == digest(D / "transformer_e1_lock.json")
    output = dest / "heldout.json"
    if output.exists():
        raise ValueError("held-out evaluation already recorded")
    score, dropped = [], []
    for root, split_seed in ROOTS:
        where = dest / str(root)
        if not all((where / f"k{k}_{arm}.pt").is_file() for k in MODES for arm in ARMS):
            dropped.append(root)
            continue
        tr, va, te = split(P, split_seed, cfg["fraction"])
        packet = handoff(tr)
        for k in MODES:
            a, ref = targets(root, k, packet, "cpu")
            assert json.loads((where / f"k{k}_sources.json").read_bytes()) == ref
            for arm in ARMS:
                f = where / f"k{k}_{arm}.pt"
                v = get(f, "cpu")
                assert v["found"] is None and v["test"] is None
                assert v["seed"] == root + (321007 if arm.startswith("withdrawal_then_") else 221003)
                assert torch.allclose(v["incoming"], a[arm], atol=3e-7, rtol=0)
                assert v["history"][-1]["step"] == cfg["steps"]
                m = ArithmeticTransformer(P, cfg["d"], 4, cfg["activation"])
                m.load_state_dict(v["model"])
                m.eval()
                with torch.no_grad():
                    q = (m(packet)/T).softmax(-1)
                assert torch.allclose(q, v["outgoing"], atol=4e-6, rtol=2e-5)
                d = evaluate(m, te, full=True)
                d.update(phase_target=phase_probe(m, te, k),
                         phase_alternative=phase_probe(m, te, 8-k))
                with torch.no_grad():
                    orig = m(te)
                    reverse = m(te.flip(-1))
                    d["operand_reversal_max_logit_delta"] = float((orig-reverse).abs().max())
                    d["operand_reversal_top1_changes"] = int((orig.argmax(-1)!=reverse.argmax(-1)).sum())
                    hook = m.b.register_forward_hook(lambda module, inputs, output: torch.zeros_like(output))
                    try:
                        bare = m(te)
                    finally:
                        hook.remove()
                    y = label(te, P)
                    d["mlp_ablation_ce_delta"] = float(F.cross_entropy(bare,y)-F.cross_entropy(orig,y))
                    d["mlp_ablation_accuracy"] = float((bare.argmax(-1)==y).float().mean())
                score.append(dict(root=root, mode=k, arm=arm, path=str(f.relative_to(dest)),
                                  sha256=digest(f), outcome=d))
                if arm == "withdrawal":
                    a.update(second_stage(a, v["outgoing"], packet, root))
    savejson(output, dict(scored=score, censored=dropped,
                         caveat="New fits; same E1 stock/split previously used. Not independent replication."))
    print(f"audited {len(score)} checksummed fits; censored {dropped}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("train","smoke","audit"))
    a = ap.parse_args()
    torch.set_num_threads(2)
    if a.stage == "audit":
        return audit(DEST)
    cfg = {k:v for k,v in ROSTER.items() if k not in ("roots","generations")}
    if a.stage == "smoke":
        return train(BASE / "e3_sixhour_smoke", ROOTS[:1],
                     dict(cfg, d=24, steps=4, device="cpu"), smoke=True)
    train(DEST, ROOTS, cfg)


if __name__ == "__main__":
    main()
