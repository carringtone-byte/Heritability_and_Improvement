"""Intervene in a canonical phase frame to separate bilinear gains from readout."""
from pathlib import Path

import numpy as np
import torch

from mechanistic.circuits import frequency_power, scores
from mechanistic.run import OUT
from src.data import P, answers, digest, dump, load

# Each row maps a canonical sum or difference basis function to the product
# coordinates [cos(a)cos(b), cos(a)sin(b), sin(a)cos(b), sin(a)sin(b)].
TRANSFORM = .5*np.array([[1, 0, 0, -1], [0, 1, 1, 0],
                         [1, 0, 0, 1], [0, -1, 1, 0]])
FORKS = {
    "E1": [("R", "H", g) for g in (1, 10)] + [("R", "S", g) for g in (1, 10)],
    "E3": [("Q4", "R", g) for g in (1, 5, 10)],
    "E4": [("SWAP", "R", 5)],
    "E5": [("EXPLICIT", "R", 10)],
    "E6": [("BRIDGE", ctrl, g) for ctrl in ("BRIDGE_H", "BRIDGE_N") for g in (5, 10)],
}


def components(record, task):
    path = record["checkpoint"]
    if digest(path) != record["checkpoint_sha256"]:
        raise ValueError(f"Changed checkpoint {path}")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    kernel = saved["kernel"].numpy().astype(np.float64)
    kernel /= np.linalg.norm(kernel, axis=1, keepdims=True).clip(min=1e-12)
    k = TRANSFORM @ kernel
    if task == "sub":
        k = k[:, [2, 3, 0, 1], :]
    readout = saved["readout.weight"].numpy().astype(np.float64).reshape(P, -1, 2).transpose(1, 2, 0)
    u, singular, v = np.linalg.svd(k[:, :2, :])
    gain = (u * singular[:, None, :]) @ u.transpose(0, 2, 1)
    oriented_readout = u @ v @ readout
    return gain, oriented_readout, k[:, 2:, :] @ readout, saved["readout.bias"].numpy(), singular


def phase_basis(y):
    phase = y[:, None]*(2*np.pi/P)*np.arange(1, (P+1)//2)
    return np.stack((np.cos(phase), np.sin(phase)), axis=-1)


def metrics(logits, y, mode):
    out = frequency_power(logits, y)["fraction"]
    sign = 1 if mode == 1 else -1
    return {"signed_spectrum": sign*(out[0]-out[6]) if out else None,
            "scores": scores(torch.from_numpy(logits), torch.from_numpy(y)).tolist()}


def hybrid(recipient, donor, held, task, mode):
    a, dec_a, nuisance, bias, rank_a = components(recipient, task)
    b, dec_b, _, _, rank_b = components(donor, task)
    y = answers(held, task)
    anti_y = answers(held, "sub" if task == "add" else "add")
    harmonic = phase_basis(y)
    residue = np.einsum("nki,kic->nc", phase_basis(anti_y), nuisance) + bias

    def predict(gain, readout):
        return metrics(np.einsum("nki,kic->nc", harmonic, gain @ readout) + residue, y, mode)

    norms_a = np.linalg.norm(dec_a, axis=(1, 2), keepdims=True).clip(min=1e-12)
    norms_b = np.linalg.norm(dec_b, axis=(1, 2), keepdims=True).clip(min=1e-12)
    return {"base": predict(a, dec_a), "gain": predict(b, dec_a),
            "readout": predict(a, dec_b), "readout_amplitude": predict(a, dec_a/norms_a*norms_b),
            "readout_direction": predict(a, dec_b/norms_b*norms_a), "both": predict(b, dec_b),
            "min_relative_singular": float(min(np.min(rank_a[:, 1]/rank_a[:, 0].clip(min=1e-12)),
                                               np.min(rank_b[:, 1]/rank_b[:, 0].clip(min=1e-12))))}


def run():
    rows = []
    torch.set_num_threads(1)
    for study, forks in FORKS.items():
        root = Path("runs") / study / "confirmation"
        plan = load(root / "plan.json")
        closure = load(root / "closed.json")
        index = {}
        for identifier, mode, checksum in closure["fits"]:
            keys = identifier.split("/")
            if not any(keys[2] in f[:2] and keys[1] == f"g{f[2]:02d}" for f in forks):
                continue
            path = root / "fits" / identifier / "complete.json"
            if digest(path) != checksum:
                raise ValueError(f"Changed fit {path}")
            record = load(path)
            index[record["block"], record["generation"], record["arm"], mode] = record
        for a, b, g in forks:
            for block in plan["blocks"]:
                idx = block["index"]
                sealed = Path("sealed") / study / "confirmation" / f"block_{idx}.json"
                if digest(sealed) != block["test_sha256"]:
                    raise ValueError("Test split changed")
                held = np.array(load(sealed)["test"])
                for mode in (1, 7):
                    left, right = index[idx, g, a, mode], index[idx, g, b, mode]
                    if left["task"] != right["task"]:
                        raise ValueError("Grafts require matching task phase conventions")
                    for recipient, donor in ((left, right), (right, left)):
                        result = hybrid(recipient, donor, held, left["task"], mode)
                        rows.append({"study": study, "block": idx, "mode": mode, "generation": g,
                                     "recipient": recipient["arm"], "donor": donor["arm"],
                                     "recipient_id": recipient["id"], "donor_id": donor["id"], **result})
    dump(OUT/"GAUGE_GRAFTS.json", rows)
    print(f"Computed {len(rows)} crossed phase-frame hybrids.")


if __name__ == "__main__":
    run()
