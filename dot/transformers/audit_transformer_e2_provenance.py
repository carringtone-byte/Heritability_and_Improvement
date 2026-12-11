"""Replay E2 provenance from saved weights, without evaluating held-out pairs."""
import argparse
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

from run_transformer_e2 import verify_roster
from transformer_calibration import label, split
from transformer_e1 import P, T, MODES, evaluate, savejson
from transformer_e2_candidate import digest, model_from
from transformer_e2_recipes import ARMS, BASE_LR, BASE_WD, LRS, WDS, Recipe

D = Path(__file__).resolve().parent


def check(ok, where):
    if not ok:
        raise ValueError(str(where))


def audit_recipe(arm, old, sums, generation, seed, z):
    if arm == "fixed":
        return old, 0
    rng = np.random.default_rng(seed)
    is_lr = generation % 2 == 1
    previously = old.lr if is_lr else old.wd
    n = len(LRS) if is_lr else len(WDS)
    options = [i for i in range(n) if abs(i-previously) == 1]
    good = None
    if arm == "global_random":
        lr, wd = int(rng.integers(len(LRS))), int(rng.integers(len(WDS)))
        order = rng.permutation(len(sums))
    else:
        if arm == "local_random":
            new = int(rng.choice(options))
            order = rng.permutation(len(sums))
        else:
            alternatives = z.copy()
            alternatives[np.arange(len(sums)), sums] = -np.inf
            margins = z[np.arange(len(sums)), sums] - alternatives.max(axis=1)
            good = margins > 0
            up = (good.mean() < .985 or generation <= 3) if is_lr else np.median(margins) >= 2
            new = max(options) if up else min(options)
            subset = rng.choice(len(sums), int(.67*len(sums)), replace=False)
            sampled = sorted(subset, key=margins.__getitem__)
            allrows = sorted(range(len(sums)), key=margins.__getitem__)
            order = [i for i in sampled if good[i]] + [i for i in allrows if good[i]] + allrows
        lr, wd = (new, old.wd) if is_lr else (old.lr, new)
    ids = first_distinct(sums, order)
    return Recipe(lr, wd, ids), sum(not good[i] for i in ids) if good is not None else 0


def first_distinct(sums, order):
    seen = {}
    for i in order:
        seen.setdefault(sums[i], int(i))
        if len(seen) == 5:
            return tuple(seen.values())
    raise ValueError("insufficient distinct outcomes")


@torch.no_grad()
def audit(dst, prefix=False):
    torch.set_num_threads(1)
    cfg = json.loads((dst/"manifest.json").read_bytes())
    src = dst/"search.json"
    index = {}
    if not prefix:
        data = json.loads(src.read_bytes())
        verify_roster(dst, cfg, data)
        check(data["lr_grid"] == list(LRS) and data["wd_grid"] == list(WDS), "grids")
        index = {(r["root"], r["mode"], r["arm"]): r for r in data["roots"]}
    else:
        check(not src.exists(), "use full audit when search.json exists")
    if dst == D/"transformer_runs"/"e2_search_locked":
        check(cfg == json.loads((D/"transformer_e2_lock.json").read_bytes()), "unlocked manifest")
    count = dict(founders=0, race=0, factorial=0, rounds=0)
    train_max, packet_max = 0., 0.
    for weight, splitkey in cfg["roots"]:
        tr, va, _ = split(P, splitkey, .72)
        sums = label(tr, P).numpy()
        base = Recipe(BASE_LR, BASE_WD, first_distinct(sums, range(len(sums))))
        rp = dst/str(weight)

        def load(path):
            return torch.load(path, map_location="cpu", weights_only=True)

        def close(got, want, path, field, atol, rtol):
            if got.shape != want.shape or not torch.allclose(got, want, atol=atol, rtol=rtol):
                raise ValueError(f"{path}: {field} mismatch")
            return float((got - want).abs().max())

        def score(actual, saved, path):
            # Eval contains integer-keyed ablations; JSON stringifies those keys.
            a, b = json.dumps(actual, sort_keys=True), json.dumps(saved, sort_keys=True)
            aa, bb = json.loads(a), json.loads(b)
            def cmp(x, y):
                if isinstance(x, dict):
                    return x.keys() == y.keys() and all(cmp(x[k], y[k]) for k in x)
                if isinstance(x, list):
                    return len(x) == len(y) and all(cmp(u, v) for u, v in zip(x, y))
                if isinstance(x, int):
                    return x == y
                return np.isclose(x, y, atol=3e-5, rtol=2e-4)
            check(cmp(aa, bb), f"{path}: validation discrepancy")

        def child(path, recipe, teacher, seed):
            nonlocal train_max, packet_max
            x = load(path)
            spec = dict(seed=seed, width=cfg["d"], steps=cfg["steps"], dose=cfg["dose"],
                        lr_id=recipe.lr, wd_id=recipe.wd, ids=list(recipe.ids))
            check(x["spec"] == spec and x["mode_blind"] is True, f"{path}: fit spec")
            target = (teacher[list(recipe.ids)]/T).softmax(-1)
            packet_max = max(packet_max, close(x["incoming"], target, path, "packet", 2e-6, 2e-5))
            m = model_from(x, cfg["d"], tr.device)
            train_max = max(train_max, close(x["training_logits"], m(tr), path, "train logits", 5e-5, 3e-5))
            score(evaluate(m, va), x["dev"], path)
            return x

        for mode in MODES:
            p = rp/f"founder_{mode}.pt"
            if prefix and not p.exists():
                continue
            f = load(p)
            check(f["seed"] == weight and f["found"] == mode and f["test"] is None
                  and f["incoming"] is None and f["history"][-1]["step"] == cfg["founder_steps"],
                  f"{p}: founder spec")
            fm = model_from(f, cfg["d"], tr.device)
            g0 = fm(tr)
            close(f["outgoing"], (fm(tr[list(base.ids)])/T).softmax(-1), p, "outgoing", 2e-6, 2e-5)
            score(evaluate(fm, va), f["history"][-1]["validation"], p)
            count["founders"] += 1
            for arm in ARMS:
                r = index.get((weight, mode, arm))
                recipe, live, previous = base, g0, None
                rounds = cfg["generations"]
                for g in range(1, rounds+1):
                    paths = [rp/f"m{mode}_{arm}_g{g:02d}_c{s}.pt" for s in range(2)]
                    if prefix and not all(p.exists() for p in paths):
                        break
                    teacher = g0 if arm in ("fixed", "frozen_search") else live
                    challenger, fallback = audit_recipe(arm, recipe, sums, g, weight+66601*g, teacher.numpy())
                    states = [child(p, q, teacher, weight+100003*g+25013*s)
                              for s, (p,q) in enumerate(zip(paths, (recipe, challenger)))]
                    a, b = [x["dev"] for x in states]
                    sign = 1 if mode == 1 else -1
                    eligible = [all(sign*x[k] >= .02 for k in ("spectral","causal")) for x in (a,b)]
                    better = b["correct"] > a["correct"] or (b["correct"] == a["correct"] and b["ce"] < a["ce"] - .01)
                    winner = int(arm != "fixed" and eligible[1] and (not eligible[0] or better))
                    recipe = challenger if winner else recipe
                    if r is not None:
                        y = r["rounds"][g-1]
                        want = asdict(recipe)
                        want["ids"] = list(want["ids"])
                        check(y["chosen_recipe"] == want and y["winner"] == winner and
                              y["fallback_rows"] == int(fallback) and y["neither_passes"] == (not any(eligible)) and
                              y["candidates"] == json.loads(json.dumps([a,b])), f"{paths[0]}: promotion ledger")
                    previous, live = live, states[winner]["training_logits"]
                    count["race"] += 2
                    count["rounds"] += 1
                else:
                    if arm == "adaptive":
                        for hp, packet, source in product(range(2), repeat=3):
                            q = Recipe(recipe.lr if hp else base.lr, recipe.wd if hp else base.wd,
                                       recipe.ids if packet else base.ids)
                            for rep in range(cfg["factorial_replicates"]):
                                p = rp/f"m{mode}_factor_{hp}{packet}{source}_r{rep}.pt"
                                if prefix and not p.exists():
                                    continue
                                child(p, q, previous if source else g0, weight+5098151+32117*rep)
                                count["factorial"] += 1
    out = dict(checkpoint_counts=count, train_logit_max_abs=train_max, packet_max_abs=packet_max,
               prefix_only=prefix, search_sha256=None if prefix else digest(src),
               heldout_scored=False)
    if not prefix:
        check(sum(count[k] for k in ("founders","race","factorial")) ==
              len(cfg["roots"])*len(MODES)*(1+len(ARMS)*cfg["generations"]*2+8*cfg["factorial_replicates"]),
              "incomplete replay")
        savejson(dst/"provenance_audit.json", out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", choices=("smoke","locked"))
    ap.add_argument("--prefix", action="store_true")
    a = ap.parse_args()
    print(json.dumps(audit(D/"transformer_runs"/f"e2_search_{a.run}", a.prefix), indent=2))
