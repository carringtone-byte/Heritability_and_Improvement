"""Mode-blind mod-127 competence check, separate from the locked p61 run."""
import argparse
import hashlib
import math
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from transformer_calibration import ArithmeticTransformer, label, split
from transformer_e1_scale import savejson, savept

DEST = Path(__file__).resolve().parent / "transformer_runs"
ROOTS = ((727127, 777131), (727151, 777143), (727169, 777173))


@torch.no_grad()
def metrics(model, data, chunk=512):
    count = torch.zeros((), dtype=torch.long, device=data.device)
    total = torch.zeros((), dtype=torch.float64, device=data.device)
    for x in data.split(chunk):
        y = label(x, model.p)
        z = model(x)
        count += (z.argmax(-1) == y).sum()
        total += F.cross_entropy(z, y, reduction="none").sum(dtype=torch.float64)
    return dict(accuracy=int(count) / len(data), correct=int(count),
                count=len(data), ce=float(total) / len(data))


def run_root(out, p, width, steps, device, seed, split_seed, *, force_replacement=False):
    out.mkdir(parents=True, exist_ok=True)
    cfg = dict(p=p, width=width, steps=steps, device=device, seed=seed,
               split_seed=split_seed, fraction=.8, lr=.003, wd=1., batch=512,
               schedule="cosine_tail", purpose="mode_blind_development")
    if force_replacement:
        cfg["force_replacement"] = True
    final = out / "result.json"
    if final.exists():
        import json
        row = json.loads(final.read_bytes())
        assert row["config"] == cfg
        cp = out / f"step_{steps:06d}.pt"
        assert row["checkpoint_sha256"] == hashlib.sha256(cp.read_bytes()).hexdigest()
        return row
    tr, va, te = split(p, split_seed, cfg["fraction"])
    split_sizes = list(map(len, (tr, va, te)))
    split_hashes = [hashlib.sha256(x.numpy().tobytes()).hexdigest() for x in (tr, va, te)]
    tr, va = tr.to(device), va.to(device)
    torch.manual_seed(seed)
    m = ArithmeticTransformer(p, width).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"],
                            fused=tr.is_cuda)
    rng = torch.Generator(device=device).manual_seed(seed + 43218)
    draws = torch.randint(len(tr), (steps, cfg["batch"]), generator=rng, device=device)
    # Same fixed dose as p61. No intervention, no packet, no test evaluation.
    checkpoints = tuple(sorted({max(1, steps // 4), max(1, steps // 2), steps}))
    elapsed, start, hist = 0., 0, []
    for i in reversed(checkpoints):
        path = out / f"step_{i:06d}.pt"
        if path.exists():
            saved = torch.load(path, map_location=device, weights_only=True)
            assert saved["config"] == cfg and saved["step"] == i
            m.load_state_dict(saved["model"])
            opt.load_state_dict(saved["optimizer"])
            elapsed, start, hist = saved["seconds"], i, saved["history"]
            break
    t0 = time.perf_counter()
    with_replacement = force_replacement or len(tr) > cfg["batch"]
    for i in range(start + 1, steps + 1):
        t = max(0., (i - 1 - steps / 3) / (2 * steps / 3 - 1))
        opt.param_groups[0]["lr"] = cfg["lr"] * (.05 + .95 * (1 + math.cos(math.pi*t)) / 2)
        opt.zero_grad(set_to_none=True)
        x = tr[draws[i-1]] if with_replacement else tr
        F.cross_entropy(m(x), label(x,p)).backward()
        opt.step()
        if i in checkpoints:
            hist.append(dict(step=i, validation=metrics(m, va)))
            savept(out / f"step_{i:06d}.pt", dict(config=cfg, step=i,
                   model=m.state_dict(), optimizer=opt.state_dict(),
                   history=hist, seconds=elapsed + time.perf_counter() - t0))
            print(seed, hist[-1], flush=True)
    cp = out / f"step_{steps:06d}.pt"
    row = dict(config=cfg, splits=split_sizes, split_sha256=split_hashes,
               parameters=sum(x.numel() for x in m.parameters()), history=hist,
               examples_seen=(cfg["batch"] if with_replacement else len(tr))*steps,
               checkpoint_sha256=hashlib.sha256(cp.read_bytes()).hexdigest())
    savejson(final, row)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    smoke = ap.parse_args().smoke
    torch.set_num_threads(2)
    out = DEST / ("scaling_p127_smoke" if smoke else "scaling_p127_dev_6k")
    rows = [run_root(out / str(seed), 13 if smoke else 127, 24 if smoke else 96,
                     4 if smoke else 6000, "cpu" if smoke else "cuda", seed, ss)
            for seed, ss in (ROOTS[:1] if smoke else ROOTS)]
    acc = [r["history"][-1]["validation"]["accuracy"] for r in rows]
    summary = dict(roots=rows, endpoint_accuracy=acc, smoke=smoke,
                   gate_pass=(None if smoke else min(acc) >= .9 and sum(acc)/len(acc) >= .95))
    savejson(out / "summary.json", summary)
    print("Development only:", acc, "gate_pass:", summary["gate_pass"], flush=True)


if __name__ == "__main__":
    main()

