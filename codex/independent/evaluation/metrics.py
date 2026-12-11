"""Fourier diagnostics and train-fitted activation interventions."""
import numpy as np
import torch
import torch.nn.functional as F

from src.data import P

SITES = ("attention", "mlp", "final")


def relative(z, y):
    return np.take_along_axis(z, (y[:, None] + np.arange(P)) % P, axis=1) - z.mean(1, keepdims=True)


def geometry(z, y):
    r = relative(np.asarray(z, dtype=np.float64), np.asarray(y))
    transform = np.fft.rfft(r, norm="ortho")[:, 1:]
    power = (2 * abs(transform) ** 2).mean(0)
    norm = power.sum()
    coherent = 2 * abs(transform.mean(0)) ** 2
    q = power / norm if norm > 1e-12 else None
    phase = abs(transform.mean(0)) / np.maximum(abs(transform).mean(0), 1e-12)
    return {"power": power.tolist(), "spectrum": None if q is None else q.tolist(),
            "contrast": None if q is None else float(q[0] - q[6]),
            "coherent_power": coherent.tolist(), "phase_consistency": phase.tolist(),
            "aligned_projection": (transform.mean(0).real * (2 / P) ** .5).tolist(),
            "logit_norm": float(np.linalg.norm(z, axis=1).mean()),
            "sum_variance": float(np.mean([r[y == s].var(axis=0).mean() for s in np.unique(y)]))}


def scores(z, y):
    correct = z.gather(1, y[:, None]).squeeze(1)
    other = z.masked_fill(F.one_hot(y, P).bool(), -torch.inf).max(1).values
    return dict(zip(("loss", "accuracy", "margin"),
                    torch.stack([F.cross_entropy(z, y),
                                 (z.argmax(1) == y).float().mean(), (correct - other).mean()]).tolist()))


def characters(y, modes):
    phases = y[:, None] * np.asarray(modes)[None, :] * (2 * np.pi / P)
    return np.stack([np.cos(phases), np.sin(phases)], axis=2).reshape(len(y), -1)


def subspaces(h, pairs, y, modes, ridge=1e-3):
    mean = h.mean(0)
    nuisance = np.column_stack([np.ones(len(y)), np.eye(P)[pairs[:, 0]], np.eye(P)[pairs[:, 1]]])
    targets = characters(y, modes)
    design = np.column_stack([nuisance, targets])
    gram = design.T @ design + ridge * np.eye(design.shape[1])
    coeff = np.linalg.solve(gram, design.T @ (h - mean))[-targets.shape[1]:]
    bases = {}
    for i, k in enumerate(modes):
        basis, singular, _ = np.linalg.svd(coeff[2*i:2*i+2].T, full_matrices=False)
        bases[k] = basis[:, singular > max(1e-10, singular[0] * 1e-7)]
    return mean, bases


def energy(centered, basis):
    return float(np.mean(np.sum((centered @ basis) ** 2, axis=1)))


def random_controls(centered, basis, rng, draws=48):
    rank = basis.shape[1]
    if rank == 0:
        return basis, basis
    target = energy(centered, basis)
    candidates = [np.linalg.qr(rng.normal(size=basis.shape))[0] for _ in range(draws)]
    energies = [energy(centered, candidate) for candidate in candidates]
    nearest = int(np.argmin(np.abs(np.asarray(energies) - target)))
    # An energy-calibrated projection keeps random orientation and rank. Strength
    # is fixed on training data; held-out removed energy is reported separately.
    matched = candidates[nearest] * np.sqrt(target / max(energies[nearest], 1e-20))
    return candidates[0], matched


def intervene(model, site, x, y, base, mean, basis, keep=False, calibrated=False):
    mean = torch.as_tensor(mean, device=x.device, dtype=torch.float32)
    vectors = torch.as_tensor(basis, device=x.device, dtype=torch.float32)
    if calibrated:
        vectors_right = F.normalize(vectors, dim=0)
    else:
        vectors_right = vectors
    recorded = []

    def change(h):
        component = ((h - mean) @ vectors) @ vectors_right.T
        recorded.append(float(component.square().sum(1).mean()))
        return mean + component if keep else h - component

    measured = scores(model(x, (site, change)), y)
    return {"metrics": measured, "damage": {k: measured[k] - base[k] for k in measured},
            "rank": basis.shape[1], "energy": recorded[0]}


@torch.inference_mode()
def measure(model, train, held, key, sites=SITES, full=False):
    model.eval()
    x_train, y_train = train
    x, y = held
    z, held_trace = model(x, trace=True)
    _, trace = model(x_train, trace=True)
    y_np, train_y = y.cpu().numpy(), y_train.cpu().numpy()
    base = scores(z, y)
    result = {"base": base, "output": geometry(z.cpu().numpy(), y_np), "sites": {}}
    for name, weights in {"embedding": model.embedding_matrix(), "unembedding": model.readout.weight}.items():
        values = weights.cpu().numpy()
        result[name] = (2 * abs(np.fft.rfft(values, axis=0, norm="ortho")[1:]) ** 2).sum(1).tolist()
    rng = np.random.default_rng(key)
    modes = tuple(range(1, 16)) if full else (1, 7)
    for site in sites:
        h_train = trace[site].cpu().numpy().astype(np.float64)
        mean, bases = subspaces(h_train, x_train.cpu().numpy(), train_y, modes)
        centered = h_train - mean
        hidden = held_trace[site].cpu().numpy() - mean
        site_result = {"modes": {}, "overlap": float(np.linalg.norm(bases[1].T @ bases[7], "fro") ** 2)}
        for mode, basis in bases.items():
            r = {"train_energy": energy(centered, basis), "held_energy": energy(hidden, basis)}
            regressors = np.column_stack([np.ones(len(centered)), centered])
            target = characters(train_y, (mode,))
            coeff = np.linalg.solve(regressors.T @ regressors + .01 * np.eye(regressors.shape[1]),
                                    regressors.T @ target)
            truth = characters(y_np, (mode,))
            prediction = np.column_stack([np.ones(len(hidden)), hidden]) @ coeff
            r["probe_r2"] = float(1 - ((truth - prediction) ** 2).sum() /
                                   np.maximum(((truth - truth.mean(0)) ** 2).sum(), 1e-12))
            r["remove"] = intervene(model, site, x, y, base, mean, basis)
            if mode in (1, 7):
                random, matched = random_controls(centered, basis, rng)
                r["random"] = intervene(model, site, x, y, base, mean, random)
                r["matched"] = intervene(model, site, x, y, base, mean, matched, calibrated=True)
                r["keep"] = intervene(model, site, x, y, base, mean, basis, keep=True)
                r["random_keep"] = intervene(model, site, x, y, base, mean, random, keep=True)
                r["matched_keep"] = intervene(model, site, x, y, base, mean, matched,
                                               keep=True, calibrated=True)
                for patch_name, vectors in (("target", basis), ("random", random)):
                    for offset in (0, 1):
                        donors = np.array([np.flatnonzero(train_y == (s + offset) % P)[0] for s in y_np])
                        donor = torch.as_tensor(h_train[donors], device=x.device, dtype=torch.float32)
                        v = torch.as_tensor(vectors, device=x.device, dtype=torch.float32)
                        patched = model(x, (site, lambda h: h + ((donor - h) @ v) @ v.T))
                        patch_y = (y + offset) % P
                        r[f"patch_{patch_name}_{offset}"] = scores(patched, patch_y)
            site_result["modes"][str(mode)] = r
        joint = np.concatenate([bases[1], bases[7]], axis=1)
        orthogonal, singular, _ = np.linalg.svd(joint, full_matrices=False)
        site_result["combined"] = intervene(model, site, x, y, base, mean, orthogonal[:, singular > 1e-7])
        site_result["interaction"] = site_result["combined"]["damage"]["loss"] - sum(
            site_result["modes"][str(k)]["remove"]["damage"]["loss"] for k in (1, 7))
        result["sites"][site] = site_result
    return result

