"""Post hoc E3 intervention: change only the incoming packet, then refit a matched child."""
import argparse
from pathlib import Path

import numpy as np
import torch

from evaluation.metrics import geometry
from mechanistic.circuits import native_routes, grid_fourier, scores
from mechanistic.run import OUT
from src.data import P, answers, digest, dump, load, seed, training_view
from src.packet import control, decode, encode, entropy
from src.train import fit, model_at, setup, tensors

E3 = Path("runs/E3/confirmation")
CUTOFFS = (1, 5, 10)
ARMS = ("packet_replay", "entropy_matched_dense", "entropy_matched_shuffle", "phase_swap", "unrounded")


def as_probabilities(logits):
    z = logits - logits.max(1, keepdims=True)
    mass = np.exp(z)
    return mass / mass.sum(1, keepdims=True)


def match_entropy(logits, target):
    """Preserve the dense teacher's ordering, solving a separate scale per example."""
    low = np.zeros(len(logits))
    high = np.full(len(logits), 64.)
    for _ in range(35):
        scale = (low + high) / 2
        high_entropy = entropy(as_probabilities(logits * scale[:, None])) > target
        low[high_entropy] = scale[high_entropy]
        high[~high_entropy] = scale[~high_entropy]
    return as_probabilities(logits * ((low + high) / 2)[:, None])


def phase_swap(q, labels, mode):
    # Answer-relative reindexing maps cos(kd) onto cos(7kd) or its inverse.
    multiplier = 7 if mode == 1 else pow(7, -1, P)
    old = (labels[:, None] + (np.arange(P) - labels[:, None])*multiplier) % P
    return np.take_along_axis(q, old, axis=1)


def run(device):
    plan = load(E3 / "plan.json")
    closure = load(E3 / "closed.json")
    result = OUT / "codec_replay"
    result.mkdir(parents=True, exist_ok=True)
    rows = []
    for identifier, mode, checksum in closure["fits"]:
        record_path = E3 / "fits" / identifier / "complete.json"
        if digest(record_path) != checksum:
            raise ValueError("Fit metadata no longer matches training closure")
        record = load(record_path)
        generation = record["generation"]
        if record["arm"] != "Q4" or generation not in CUTOFFS:
            continue
        b = record["block"]
        block = plan["blocks"][b]
        output = result / f"b{b}_g{generation}_m{mode}.json"
        if output.exists():
            rows.extend(load(output))
            continue
        data = training_view(block["view"])
        sealed = Path("sealed/E3/confirmation") / f"block_{b}.json"
        if digest(sealed) != block["test_sha256"] or digest(block["view"]) != block["data_sha256"]:
            raise ValueError("Dataset hash mismatch")
        held = np.array(load(sealed)["test"])
        teacher_record = load(E3 / "fits" / record["packet_metadata"]["parent"] / "complete.json")
        if digest(teacher_record["checkpoint"]) != teacher_record["checkpoint_sha256"]:
            raise ValueError("Teacher checkpoint hash mismatch")
        if digest(record["packet_path"]) != record["packet_sha256"]:
            raise ValueError("Received packet hash mismatch")
        raw = Path(record["packet_path"]).read_bytes()
        ids, q, temp = decode(raw)
        labels = answers(ids)
        config = record["configuration"]
        with torch.inference_mode():
            teacher = model_at(config, device, checkpoint=teacher_record["checkpoint"]).eval()
            teacher_logits = teacher(tensors(ids, device)[0]).cpu().numpy().astype(np.float64) / temp
        conditions = {
            "packet_replay": q,
            "entropy_matched_dense": match_entropy(teacher_logits, entropy(q)),
            "entropy_matched_shuffle": control(q, ids, "shuffle", seed("mechanistic-replay", b, generation)),
            "phase_swap": phase_swap(q, labels, mode),
            "unrounded": as_probabilities(teacher_logits),
        }
        segment = []
        for arm in ARMS:
            packet = raw if arm == "packet_replay" else encode(ids, conditions[arm], 32, temp)
            # Every counterfactual sees only the altered training packet. The sealed
            # answers are evaluated after this fit and never enter an optimizer.
            model, stats = fit(data, config, device, record["seed"], packet)
            with torch.inference_mode():
                x, y = tensors(np.arange(P*P), device)
                indices = torch.as_tensor(held, device=device)
                z, trace = model.eval()(x, trace=True)
                value = z.cpu().numpy()
                spectrum = geometry(value[held], answers(held))
                causal = native_routes(model, trace, z, y, indices, "add", mode)
                received = decode(packet)[1]
                result_row = {
                    "block": b, "generation": generation, "mode": mode, "arm": arm,
                    "baseline_fit": identifier, "initialization": stats["initialization_sha256"],
                    "matches_original_initialization": stats["initialization_sha256"] == record["initialization_sha256"],
                    "updates": stats["updates"], "train_examples": stats["train_examples"], "seconds": stats["seconds"],
                    "scores": scores(z, y, indices).tolist(),
                    "signed_spectral": spectrum["contrast"] * (1 if mode == 1 else -1),
                    "target_channel_remove_scores": causal["heldout"]["remove_one"][mode-1],
                    "opposite_channel_remove_scores": causal["heldout"]["remove_one"][7-mode],
                    "packet_entropy": float(entropy(received).mean()),
                    "max_entropy_delta_vs_q4": float(np.max(np.abs(entropy(received) - entropy(q)))),
                    "packet_accuracy": float(np.mean(received.argmax(1) == labels)),
                    "packet_spectral": geometry(received, labels)["contrast"],
                    "correct_grid_fraction": grid_fourier(value, "add")["correct_fraction"]}
            if not result_row["matches_original_initialization"]:
                raise ValueError("Intervention was not matched to original initialization")
            segment.append(result_row)
        dump(output, segment)
        rows.extend(segment)
        print(f"Replayed block {b}, generation {generation}, mode {mode}", flush=True)
    if len(rows) != len(plan["blocks"])*len(CUTOFFS)*2*len(ARMS):
        raise ValueError("Incomplete intervention roster")
    dump(OUT / "codec_replay.json", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    run(setup(p.parse_args().device))
