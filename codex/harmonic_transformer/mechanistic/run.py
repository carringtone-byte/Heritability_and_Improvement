"""Read and analyze every closed final and landmark weight file."""
import argparse
import gzip
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from mechanistic.circuits import FREQUENCY_PAIRS, attention_controls, bilinear, frequency_power, grid_fourier, native_routes, scores, transformer
from src.data import P, answers, digest, dump, load, operands, seed, training_view
from src.packet import decode, encode, entropy
from src.train import model_at, setup, tensors

OUT = Path("outputs/mechanistic")
VERSION = 1
RADII = (.01, .03, .1, .3, 1.)


def inventories():
    for location in sorted(Path("runs").glob("*/*")):
        closure = location / "closed.json"
        if not closure.exists():
            continue
        closed = load(closure)
        if digest(location / "plan.json") != closed["plan_sha256"]:
            raise ValueError(f"Changed experimental plan {location}")
        plan = load(location / "plan.json")
        registry = {}
        datasets = {}
        for block in plan["blocks"]:
            if digest(block["view"]) != block["data_sha256"]:
                raise ValueError(f"Changed dataset {block['view']}")
            data = training_view(block["view"])
            if plan["cohort"] == "confirmation":
                sealed = Path("sealed") / plan["study"] / plan["cohort"] / f"block_{block['index']}.json"
                if digest(sealed) != block["test_sha256"]:
                    raise ValueError(f"Changed sealed split {sealed}")
                held = np.asarray(load(sealed)["test"])
            else:
                held = data["validation"]
            datasets[block["index"]] = data["train"], held
        for identifier, mode, checksum in closed["fits"]:
            entry = location / "fits" / identifier / "complete.json"
            if digest(entry) != checksum:
                raise ValueError(f"Changed fit metadata {entry}")
            run = load(entry)
            final = Path(run["checkpoint"])
            checkpoints = [(final, run["checkpoint_sha256"], run["updates"], "final")]
            checkpoints.extend((final.with_name(name + ".pt"), expected, int(name[5:]), name)
                               for name, expected in run["landmarks"].items())
            for path, expected, step, label in checkpoints:
                if path in registry:
                    raise ValueError(f"Duplicate checkpoint path {path}")
                registry[path] = (run, mode, expected, step, label)
        yield location, registry, datasets


def codec(run, logits, labels, key, label):
    p = run["packet_path"]
    if p is None:
        return None
    if digest(p) != run["packet_sha256"]:
        raise ValueError(f"Changed packet {p}")
    raw = Path(p).read_bytes()
    ids, q, temp = decode(raw)
    values = logits[ids] / temp

    def probs(z):
        shifted = z - z.max(-1, keepdims=True)
        e = np.exp(shifted)
        return e / e.sum(-1, keepdims=True)

    predicted = probs(values)
    precision = run["packet_metadata"]["precision"]
    outgoing = encode(ids, predicted, precision, temp)
    _, recoded, _ = decode(outgoing)
    family = {"precision": precision, "kind": run["packet_metadata"]["target_kind"], "bytes": len(raw),
              "entropy_in": float(entropy(q).mean()), "entropy_continuous": float(entropy(predicted).mean()),
              "entropy_reencoded": float(entropy(recoded).mean()),
              "decoded_kl": float((q * (np.log(np.maximum(q, 1e-30)) - np.log(predicted.clip(min=1e-30)))).sum(-1).mean()),
              "incoming_reencoded_equal": outgoing == raw,
              "incoming_to_continuous_l1": float(np.abs(q - predicted).sum(-1).mean()),
              "reencoded_to_continuous_l1": float(np.abs(recoded - predicted).sum(-1).mean()),
              "incoming": frequency_power(q, labels[ids]), "continuous": frequency_power(predicted, labels[ids]),
              "reencoded": frequency_power(recoded, labels[ids])}
    if precision < 32 and label == "final":
        rng = np.random.default_rng(key)
        probes = rng.normal(size=(8, *values.shape))
        probes /= np.sqrt(np.mean(probes**2, axis=(1, 2), keepdims=True))
        family["noise_rms_nats_of_tempered_logits"] = list(RADII)
        family["noise_fraction_reencoding_unchanged"] = [float(np.mean([
            encode(ids, probs(values + radius * probe), precision, temp) == outgoing
            for probe in probes])) for radius in RADII]
        family["temperature_multipliers"] = [.8, 1., 1.2]
        family["temperature_leaves_levels_unchanged"] = [
            encode(ids, probs(values / scale), precision, temp) == outgoing for scale in (.8, 1., 1.2)]
    return family


@torch.inference_mode()
def one(path, item, datasets, device, study, cohort):
    run, mode, expected, step, label = item
    if digest(path) != expected:
        raise ValueError(f"Changed checkpoint {path}")
    model = model_at(run["configuration"], device, checkpoint=path).eval()
    train_ids, holdout = datasets[run["block"]]
    ids = np.arange(P * P)
    pairs, y = tensors(ids, device, run["task"])
    train = torch.as_tensor(train_ids, device=device)
    hold = torch.as_tensor(holdout, device=device)
    logits, trace = model(pairs, trace=True)
    z, yn = logits.cpu().numpy(), y.cpu().numpy()
    key = seed("mechanistic", study, cohort, run["block"], run["generation"], step)
    architecture = run["configuration"]["architecture"].get("kind", "transformer")
    if architecture == "harmonic_transformer":
        circuits = native_routes(model, trace, logits, y, hold, run["task"], mode)
        circuits["attention_controls"] = attention_controls(model, pairs, logits, trace, y, hold)
        circuits["fitted_sites"] = transformer(model, trace, y, train, hold, operands(ids), key)
    elif architecture == "bilinear":
        circuits = bilinear(model, trace, logits, y, hold, run["task"], mode)
    else:
        circuits = transformer(model, trace, y, train, hold, operands(ids), key)
    sign = 1 if run["task"] == "add" else -1
    shifted_ids = ((ids // P + 1) % P) * P + (ids % P + 1) % P
    shifted = np.roll(z, 1+sign, axis=-1)
    centered = lambda w: w - w.mean(-1, keepdims=True)
    symmetry_error = np.linalg.norm(centered(z[shifted_ids]) - centered(shifted))
    return {"study": study, "cohort": cohort, "id": run["id"], "mode": mode,
            "block": run["block"], "arm": run["arm"], "parent": run.get("lineage_parent"),
            "teacher": (run.get("packet_metadata") or {}).get("parent"),
            "generation": run["generation"], "step": step, "label": label,
            "task": run["task"], "architecture": architecture, "checkpoint": path.as_posix(),
            "sha256": expected, "scores_heldout": scores(logits, y, hold).tolist(),
            "scores_train": scores(logits, y, train).tolist(), "scores_grid": scores(logits, y).tolist(),
            "holdout_spectrum": frequency_power(z[holdout], yn[holdout]),
            "grid_fft": grid_fourier(z, run["task"]),
            "translation_residual": float(symmetry_error / max(1e-20, np.linalg.norm(centered(z)))),
            "circuit": circuits, "packet_hash": run["packet_sha256"],
            "packet": codec(run, z, yn, key, label)}


def run_all(device, location_filter):
    OUT.mkdir(parents=True, exist_ok=True)
    all_paths = set()
    summaries = []
    for location, registry, data in inventories():
        study, cohort = location.parts[1:]
        if location_filter and location_filter != f"{study}/{cohort}":
            continue
        all_paths.update(registry)
        name = f"{study}_{cohort}"
        filename = OUT / f"{name}.jsonl.gz"
        summary = OUT / f"{name}.index.json"
        if summary.exists() and filename.exists():
            receipt = load(summary)
            if (receipt["version"] == VERSION and receipt["rows"] == len(registry)
                    and receipt["sha256"] == digest(filename)):
                summaries.append(receipt)
                continue
        print(f"{name} {len(registry)} checkpoints", flush=True)
        temporary = filename.with_suffix(".partial")
        started = time.perf_counter()
        kinds = Counter()
        with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=3) as stream:
            for index, (path, item) in enumerate(registry.items(), 1):
                row = one(path, item, data, device, study, cohort)
                stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
                kinds[row["architecture"]] += 1
                if index % 100 == 0:
                    print(f"{name} {index}/{len(registry)}", flush=True)
        temporary.replace(filename)
        receipt = {"version": VERSION, "study": study, "cohort": cohort,
                   "rows": len(registry), "path": filename.as_posix(), "sha256": digest(filename),
                   "architectures": kinds, "seconds": time.perf_counter() - started}
        dump(summary, receipt)
        summaries.append(receipt)
    if location_filter is None:
        disk = set(Path("runs").rglob("*.pt"))
        if all_paths != disk:
            raise ValueError(f"Checkpoint inventory disagrees with disk: {disk-all_paths} {all_paths-disk}")
        dump(OUT / "coverage.json", {"version": VERSION, "rows": len(all_paths),
                                    "final_checkpoints": sum(p.name == "final.pt" for p in all_paths),
                                    "landmarks": sum(p.name != "final.pt" for p in all_paths),
                                    "pair_order_zero_based": FREQUENCY_PAIRS,
                                    "score_order": ["accuracy", "cross_entropy_nats", "correct_centered_logit"],
                                    "shards": summaries})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--only", metavar="STUDY/COHORT")
    args = parser.parse_args()
    run_all(setup(args.device), args.only)
