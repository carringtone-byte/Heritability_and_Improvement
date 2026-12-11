"""Produce and finalize checkpoints without opening test data."""
import argparse
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import torch

from src.data import answers, digest, dump, load, operands, seed, training_view, P
from src.packet import control, decode, encode, entropy
from src.protocol import DESIGN, SWITCH, check_sources, make_manifest, path_for, pilot_cohorts
from src.train import environment, fit, model_at, setup, tensors


def settings(name):
    return load(DESIGN)[name]


def run_fit(root, key, data, cfg, device, init, metadata, packet=b"", task="add",
            lr_scale=1.0, founder_mode=None, checkpoints=False):
    folder = root / "fits" / key
    done = folder / "complete.json"
    if done.exists():
        record = load(done)
        if digest(record["checkpoint"]) != record["checkpoint_sha256"]:
            raise RuntimeError(f"Damaged checkpoint {key}")
        return record
    attempt = folder / uuid4().hex
    attempt.mkdir(parents=True)
    packet_path = attempt / "packet.bin"
    if packet:
        packet_path.write_bytes(packet)

    def save_point(step, model):
        torch.save(model.state_dict(), attempt / f"step_{step}.pt")

    record = {**metadata, "id": key, "attempt": attempt.name, "task": task,
              "seed": init, "packet_sha256": digest(packet_path) if packet else None,
              "packet_path": packet_path.as_posix() if packet else None,
              "packet_bytes": len(packet), "environment": environment(device),
              "configuration": cfg, "status": "running"}
    dump(attempt / "started.json", record)
    try:
        model, stats = fit(data, cfg, device, init, packet, lr_scale, task, founder_mode,
                           save_point if checkpoints else None)
        checkpoint = attempt / "final.pt"
        torch.save(model.state_dict(), checkpoint)
        record.update(stats, status="complete", checkpoint=checkpoint.as_posix(),
                      checkpoint_sha256=digest(checkpoint),
                      landmarks={p.stem: digest(p) for p in sorted(attempt.glob("step_*.pt"))})
        dump(attempt / "complete.json", record)
        dump(done, record)
        latest = stats["curve"][-1]
        print(f"{key}  train={latest['train_acc']:.3f} val={latest['val_acc']:.3f} "
              f"{stats['seconds']:.1f}s", flush=True)
        return record
    except Exception as exc:
        dump(attempt / "failed.json", {**record, "status": "failed", "error": repr(exc)})
        raise


@torch.inference_mode()
def packet_for(record, data, config, device, key, arm, task, source_task=None):
    if record is None:
        return b"", {}
    start = perf_counter()
    count = {"M1": 1, "M10": 10, "M20": 20}.get(arm, 5)
    precision = {"Q2": 2, "Q4": 4, "Q8": 8}.get(arm, 32)
    ids = data["handoff" if task == "add" else "subtraction_handoff"][:count]
    pair = operands(ids).copy()
    if task == "sub" and source_task == "add":
        pair[:, 1] = -pair[:, 1] % P
    teacher = model_at(config, device, checkpoint=record["checkpoint"]).eval()
    logits = teacher(torch.as_tensor(pair, device=device))
    temperature = config["temperature"]
    if arm in ("CAL", "T4"):
        # CAL and T4 inspect identical logits. CAL uses normalized parent entropy.
        initial = (logits / temperature).softmax(-1).cpu().numpy()
        temperature = 1.0 + 3.0 * (1.0 - float(entropy(initial).mean()) / np.log(P)) if arm == "CAL" else 4.0
    q = (logits / temperature).softmax(-1).cpu().numpy()
    kind = {"H": "hard", "S": "shuffle", "BRIDGE_H": "hard", "BRIDGE_S": "shuffle"}.get(arm, "soft")
    modified = control(q, ids, kind, key, task)
    raw = encode(ids, modified, precision, temperature)
    _, decoded, actual_temperature = decode(raw)
    return raw, {"parent": record["id"], "target_kind": kind, "precision": precision,
                 "temperature": actual_temperature, "ids": ids.tolist(),
                 "wrong_teacher_argmax": int(np.sum(q.argmax(1) != answers(ids, task))),
                 "quantization_argmax_changes": int(np.sum(modified.argmax(1) != decoded.argmax(1))),
                 "entropy": float(entropy(decoded).mean()), "raw_entropy": float(entropy(q).mean()),
                 "mean_l1_distortion": float(np.abs(decoded - modified).sum(1).mean()),
                 "zeros": int((decoded == 0).sum()), "teacher_forward_examples": count,
                 "packet_seconds": perf_counter() - start}


def founder(root, block, data, config, device, trial, mode):
    suffix = (f"{seed(block['seeds']['block'], 'stream', mode):016x}"
              if trial == "FOUNDER" else f"f{mode or 0}")
    key = f"b{block['index']}/g00/{trial}/{suffix}"
    return run_fit(root, key, data, config, device, block["seeds"]["generation"][0],
                   {"arm": trial, "generation": 0, "block": block["index"], "founder": key,
                    "data_sha256": block["data_sha256"]}, founder_mode=mode)


def child(root, plan, block, data, config, device, arm, mode, generation, founders, previous, current):
    switched = generation >= SWITCH and arm.startswith("BRIDGE")
    task = "sub" if switched else "add"
    history = previous.get((arm, mode), founders[mode])
    source = history
    if arm in ("N", "BRIDGE_N"):
        source = None
    elif arm in ("F", "AF"):
        source = founders[mode]
    elif arm == "SWAP":
        history = previous[("R", mode)]
        source = previous[("R", 8 - mode)]
    rng = seed(block["seeds"]["block"], "packet", generation)
    packet, packet_record = packet_for(source, data, config, device, rng, arm, task,
                                       None if source is None else source["task"])
    policy = 1.
    policy_record = {"kind": "fixed", "scored_candidates": 0, "channel_bytes": 0}
    if arm in ("A", "AF", "B"):
        menu = (.75, 1., 1.25)
        if arm == "B":
            index = seed(block["seeds"]["block"], "blind-policy", generation) % len(menu)
            policy_record["kind"] = "parent-blind schedule"
        else:
            loss = history["curve"][-1]["val_loss"]
            index = 2 if loss >= .05 else 0 if loss < .02 else 1
            policy_record.update(kind="parent-conditioned", validation_loss=loss)
        policy = menu[index]
        policy_record.update(menu=list(menu), proposal_id=index, channel_bytes=1)
    stream = seed(block["seeds"]["block"], "stream", mode)
    key = f"b{block['index']}/g{generation:02d}/{arm}/{stream:016x}"
    record = run_fit(root, key, data, config, device, block["seeds"]["generation"][generation],
                     {"arm": arm, "generation": generation, "block": block["index"],
                      "founder": founders[mode]["id"], "lineage_parent": history["id"],
                      "data_sha256": block["data_sha256"], "packet_metadata": packet_record,
                      "policy_proposal": policy_record}, packet, task, policy,
                     founder_mode=mode if arm == "EXPLICIT" else None,
                     checkpoints=block["index"] == 0 and arm in ("R", "A", "B") and generation in (1, 5, 10))
    current[(arm, mode)] = record
    return record


def execute(study, cohort, device):
    root = path_for(study, cohort)
    if (root / "closed.json").exists():
        raise RuntimeError(f"{root} is closed")
    plan = load(root / "plan.json")
    check_sources(plan)
    configuration = plan["config"]
    timing = perf_counter()
    ledger = []
    for block in plan["blocks"]:
        configuration = plan["config"]
        if digest(block["view"]) != block["data_sha256"]:
            raise RuntimeError("Trainer manifest changed")
        data = training_view(block["view"])
        if cohort.startswith("pilot"):
            # Every pilot profile is trained on every block. No test artifacts exist.
            for i, variant in enumerate(settings(cohort + "_grid")):
                cfg = {**configuration, **variant}
                for mode in (None, 1, 7):
                    record = founder(root, block, data, cfg, device, f"grid{i}", mode)
                    ledger.append([record["id"], mode])
            # Rank profiles on a validation-only rule shared by both modes.
            def rank(i):
                records = [load(root / "fits" / f"b{block['index']}/g00/grid{i}/f{mode}/complete.json")
                           for mode in (0, 1, 7)]
                return min(r["curve"][-1]["val_acc"] for r in records)
            chosen = max(range(len(settings(cohort + "_grid"))), key=rank)
            configuration = {**plan["config"], **settings(cohort + "_grid")[chosen]}
            founders = {mode: load(root / "fits" / f"b{block['index']}/g00/grid{chosen}/f{mode or 0}/complete.json")
                        for mode in (None, 1, 7)}
        else:
            founders = {mode: founder(root, block, data, configuration, device, "FOUNDER", mode)
                        for mode in (None, 1, 7)}
            ledger.extend([record["id"], mode] for mode, record in founders.items())
        previous = {}
        for generation in range(1, plan["generations"] + 1):
            current = {}
            for arm in plan["arms"]:
                if arm == "SWAP" and generation not in (SWITCH,):
                    continue
                if arm.startswith("BRIDGE") and generation < SWITCH:
                    continue
                for mode in ((None,) if arm == "N" else (1, 7)):
                    if arm.startswith("BRIDGE") and generation == SWITCH:
                        previous[(arm, mode)] = previous[("R", mode)]
                    record = child(root, plan, block, data, configuration, device, arm, mode,
                                   generation, founders, previous, current)
                    ledger.append([record["id"], mode])
            previous = current
    closed = {"plan_sha256": digest(root / "plan.json"), "fits": [
        [key, mode, digest(root / "fits" / key / "complete.json")] for key, mode in ledger],
        "execution_seconds": perf_counter() - timing}
    dump(root / "closed.json", closed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=(*pilot_cohorts(), "train"))
    parser.add_argument("study", choices=tuple(settings("studies")))
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()
    cfg = {k: v for k, v in load(DESIGN).items()
           if not k.endswith("_grid") and k not in ("studies", "qualification", "thresholds")}
    cohort = args.action if args.action.startswith("pilot") else "confirmation"
    if cohort.startswith("pilot") and not (path_for(args.study, cohort) / "plan.json").exists():
        make_manifest(args.study, cohort, 2, 1, cfg)
    execute(args.study, cohort, setup(args.device))


if __name__ == "__main__":
    main()

