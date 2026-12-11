"""Paired block statistics for the predeclared study contrasts."""
import itertools

import numpy as np

from src.data import seed


def paired(values, key):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if not n:
        return {"n": 0, "mean": None, "interval": None, "p": None}
    rng = np.random.default_rng(seed("analysis", key))
    boot = x[rng.integers(n, size=(5000, n))].mean(1)
    permutations = np.array(list(itertools.product([-1, 1], repeat=n)))
    p = np.mean(np.abs(permutations @ x) >= abs(x.sum()) - 1e-12)
    return {"n": n, "mean": float(x.mean()), "median": float(np.median(x)),
            "interval": np.quantile(boot, [.025, .975]).tolist() if n >= 2 else None,
            "p": float(p), "minimum_two_sided_p": 2 / 2**n if n > 1 else 1.0}


def holm(tests):
    ranked = sorted((r["p"], k) for k, r in tests.items() if r["p"] is not None)
    running = 0.0
    for index, (p, key) in enumerate(ranked):
        running = max(running, min(1., p * (len(ranked) - index)))
        tests[key]["holm_p"] = running
    return tests


COMPARISONS = {
    "E1": [("R", "H"), ("R", "S"), ("R", "N")],
    "E2": [("A", "R"), ("A", "B"), ("AF", "F"), ("R", "F")],
    "E3": [("M1", "R"), ("M10", "R"), ("M20", "R"), ("Q2", "R"), ("Q4", "R"), ("Q8", "R")],
    "E4": [("SWAP", "R"), ("R", "H"), ("R", "S")],
    "E5": [("CAL", "R"), ("CAL", "T4"), ("EXPLICIT", "R")],
    "E6": [("BRIDGE", "BRIDGE_H"), ("BRIDGE", "BRIDGE_S"), ("BRIDGE", "BRIDGE_N")],
}


def summarize(study, rows):
    g = 5 if study == "E4" else 10
    index = {(r["block"], r["generation"], r["arm"], r["mode"]): r for r in rows}
    blocks = sorted({r["block"] for r in rows})
    endpoints = ("accuracy", "loss", "spectral", "causal", "causal_random")
    if study == "E4":
        endpoints += ("interaction",)
    if study == "E2":
        endpoints += ("val_auc",)
    tests = {}
    generations = (1, 10) if study in ("E1", "E3") else (g,)
    for at in generations:
        for a, b in COMPARISONS[study]:
            for field in endpoints:
                values = []
                competent = []
                for block in blocks:
                    diffs = []
                    all_competent = True
                    for mode in (1, 7):
                        r1 = index.get((block, at, a, mode), {})
                        r2 = index.get((block, at, b, None if b == "N" else mode), {})
                        left = r1.get(field)
                        right = r2.get(field)
                        if b == "N" and field in ("spectral", "causal", "causal_random"):
                            right = r2.get(f"{field}_mode{mode}")
                        if left is not None and right is not None:
                            diffs.append(left - right)
                        all_competent &= min(r1.get("accuracy", 0.), r2.get("accuracy", 0.)) >= .9
                    if len(diffs) == 2:
                        difference = sum(diffs) / (1 if field == "spectral" else 2)
                        values.append(difference)
                        if all_competent:
                            competent.append(difference)
                identifier = f"G{at}/{a}-{b}/{field}"
                result = paired(values, f"{study}/{identifier}")
                result.update(blocks_planned=len(blocks), available_effects=values,
                              competent_only=paired(competent, f"{study}/{identifier}/competent"))
                tests[identifier] = result
    decay = []
    for block in blocks:
        founder = [index.get((block, 0, "FOUNDER", m), {}).get("spectral") for m in (1, 7)]
        if any(v is None for v in founder) or sum(founder) <= .2:
            continue
        trajectory = []
        for generation in range(1, 11):
            values = [index.get((block, generation, "R", m), {}).get("spectral") for m in (1, 7)]
            trajectory.append(None if any(v is None for v in values) else sum(values) / sum(founder))
        first = next((i for i, value in enumerate(trajectory, 1) if value is not None and value < .5), None)
        decay.append({"block": block, "retention": trajectory, "first_below_half": first,
                      "right_censored": first is None and all(v is not None for v in trajectory)})
    decisions = {}
    if study == "E5":
        competence = tests["G10/CAL-R/accuracy"]["interval"]
        retention = tests["G10/CAL-R/spectral"]["interval"]
        decisions["competence_noninferiority"] = (
            None if competence is None else competence[0] > -.02)
        decisions["retention_exceeds_smallest_effect"] = (
            None if retention is None else retention[0] > .10)
    return {"generation": g, "contrasts": holm(tests), "retention": decay, "decisions": decisions}

