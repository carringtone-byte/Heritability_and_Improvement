"""Atomic, fresh-weight candidate fits used by Transformer E2."""
import hashlib
import time

import torch
import torch.nn.functional as F

from transformer_calibration import ArithmeticTransformer, label
from transformer_e1 import P, T, evaluate, savept
from transformer_e2_recipes import LRS, WDS


def model_from(checkpoint, d, device):
    # Loading a teacher must not alter the starting weights of any future child.
    with torch.random.fork_rng(devices=[]):
        model = ArithmeticTransformer(P, d, 4, "relu")
    model = model.to(device)
    model.load_state_dict(checkpoint["model"])
    return model


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def fit_candidate(path, train, dev, teacher_logits, recipe, seed, steps, d=96, dose=.05):
    ids = torch.tensor(recipe.ids, dtype=torch.long, device=train.device)
    y = label(train, P)
    if ids.numel() != 5 or y[ids].unique().numel() != 5:
        raise ValueError("each candidate receives exactly five distinct training sums")
    if teacher_logits.shape != (len(train), P):
        raise ValueError("teacher is evaluated only on the entire training pool")
    target = (teacher_logits.detach()[ids]/T).softmax(-1)
    spec = dict(seed=int(seed), steps=int(steps), width=d, dose=dose,
                lr_id=int(recipe.lr), wd_id=int(recipe.wd), ids=list(recipe.ids))
    if path.is_file():
        saved = torch.load(path, map_location=train.device, weights_only=True)
        if saved["spec"] != spec or not torch.equal(saved["incoming"], target):
            raise ValueError(f"incompatible restart checkpoint: {path.name}")
        return saved
    t0 = time.monotonic()
    torch.manual_seed(seed)
    model = ArithmeticTransformer(P, d, 4, "relu").to(train.device)
    opt = torch.optim.AdamW(model.parameters(), lr=LRS[recipe.lr], weight_decay=WDS[recipe.wd],
                            fused=train.is_cuda)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        z = model(train)
        kd = -T*T*(target*F.log_softmax(z[ids]/T, -1)).sum(-1).mean()
        (F.cross_entropy(z, y) + dose*kd).backward()
        opt.step()
    with torch.no_grad():
        out = dict(spec=spec, model=model.state_dict(), incoming=target, mode_blind=True,
                   training_logits=model(train), dev=evaluate(model, dev),
                   seconds=time.monotonic()-t0)
    path.parent.mkdir(parents=True, exist_ok=True)
    savept(path, out)
    return out
