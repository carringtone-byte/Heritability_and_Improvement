"""Pure E2 recipe proposals and dev-only promotion, with no model access."""
from dataclasses import dataclass
import numpy as np

ARMS = ("adaptive", "local_random", "global_random", "frozen_search", "fixed")
LRS = (.001, .0015, .0021, .003, .0043, .006, .0085)
WDS = (.125, .25, .5, 1., 2., 4., 8.)
BASE_LR, BASE_WD = LRS.index(.003), WDS.index(1.)
ALIGN = .02
IMPROVE_CE = .01


@dataclass(frozen=True)
class Recipe:
    lr: int
    wd: int
    ids: tuple


def distinct(sums, order):
    picked, seen = [], set()
    for i in order:
        if sums[i] not in seen:
            picked.append(int(i))
            seen.add(sums[i])
        if len(picked) == 5:
            return tuple(picked)
    raise ValueError("need at least five distinct training outcomes")


def neighbors(old, n):
    return tuple(i for i in (old-1, old+1) if 0 <= i < n)


def propose(arm, incumbent, sums, g, seed, teacher_logits=None):
    """Bounded non-learned controller. Mode labels and validation are not inputs."""
    if arm not in ARMS or g < 1:
        raise ValueError("unknown arm or generation")
    if arm == "fixed":
        return incumbent, 0
    rng = np.random.default_rng(seed)
    sums = np.asarray(sums)
    lr, wd = incumbent.lr, incumbent.wd
    if arm == "global_random":
        return Recipe(int(rng.integers(len(LRS))), int(rng.integers(len(WDS))),
                      distinct(sums, rng.permutation(len(sums)))), 0
    want_lr = g % 2 == 1
    options = neighbors(lr, len(LRS)) if want_lr else neighbors(wd, len(WDS))
    fallback = 0
    if arm == "local_random":
        new = int(rng.choice(options))
        chosen = distinct(sums, rng.permutation(len(sums)))
    else:
        z = np.asarray(teacher_logits)
        if z.ndim != 2 or len(z) != len(sums) or not np.isfinite(z).all():
            raise ValueError("need finite teacher logits on the full training pool")
        rows = np.arange(len(z))
        masked = z.copy()
        masked[rows, sums] = -np.inf
        margin = z[rows, sums] - masked.max(-1)
        correct = margin > 0
        prefer_up = ((correct.mean() < .985 or g <= 3) if want_lr
                     else np.median(margin) >= 2.)
        new = options[-1] if prefer_up else options[0]
        eligible = rng.choice(len(sums), int(len(sums)*.67), replace=False)
        stable = np.argsort(margin[eligible], kind="stable")
        ranked = eligible[stable]
        rest = np.argsort(margin, kind="stable")
        chosen = distinct(sums, np.r_[ranked[correct[ranked]], rest[correct[rest]], rest])
        fallback = sum(not correct[i] for i in chosen)
    return Recipe(new if want_lr else lr, wd if want_lr else new, chosen), fallback


def passes(mode, score):
    if mode not in (1, 7):
        raise ValueError("expected mode 1 or 7")
    direction = 1 if mode == 1 else -1
    return min(direction*score["spectral"], direction*score["causal"]) >= ALIGN


def promote(arm, mode, current, challenger):
    if arm == "fixed" or not passes(mode, challenger):
        return 0
    if not passes(mode, current):
        return 1
    return int(challenger["correct"] > current["correct"] or
               (challenger["correct"] == current["correct"]
                and challenger["ce"] < current["ce"] - IMPROVE_CE))
