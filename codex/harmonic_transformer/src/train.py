"""Fit a fresh child from an immutable training view, packet and scalar policy."""
import math
import os
import platform
from time import perf_counter

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn.functional as F

from src.data import P, answers, operands
from src.model import ArithmeticTransformer, BilinearArithmetic, HarmonicTransformer, fingerprint
from src.packet import decode


def setup(device):
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.use_deterministic_algorithms(True)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device)


def environment(device):
    return {"python": platform.python_version(), "platform": platform.platform(),
            "torch": str(torch.__version__), "numpy": np.__version__, "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}


def tensors(ids, device, task="add"):
    return (torch.as_tensor(operands(ids), device=device),
            torch.as_tensor(answers(ids, task), device=device))


def model_at(config, device, initialization=None, checkpoint=None):
    if initialization is not None:
        torch.manual_seed(initialization)
    architecture = dict(config["architecture"])
    kind = architecture.pop("kind", "transformer")
    model = {"transformer": ArithmeticTransformer, "bilinear": BilinearArithmetic, "harmonic_transformer": HarmonicTransformer}[kind](**architecture).to(device)
    if checkpoint is not None:
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    return model


def fit(data, config, device, initialization, packet=b"", lr_scale=1.0, task="add",
        founder_mode=None, on_checkpoint=None):
    start = perf_counter()
    gpu = device.type == "cuda"
    if gpu:
        torch.cuda.reset_peak_memory_stats(device)
    x, y = tensors(data["train"], device, task)
    xv, yv = tensors(data["validation"], device, task)
    model = model_at(config, device, initialization)
    initial = fingerprint(model)
    steps, lr = config["steps"], config["lr"] * lr_scale
    graph_enabled = gpu and config.get("cuda_graph", True) and steps > 3
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=config["weight_decay"],
                                  capturable=graph_enabled, foreach=gpu)
    optimizer_empty = not optimizer.state
    indices = q = template = None
    temperature = config["temperature"]
    if packet:
        ids, q, temperature = decode(packet)
        positions = np.searchsorted(data["train"], ids)
        if not np.isin(ids, data["train"]).all():
            raise ValueError("Packet IDs must belong to training data")
        indices = torch.as_tensor(positions, device=device)
        q = torch.as_tensor(q, device=device)
    if founder_mode is not None:
        angle = (y[:, None] - torch.arange(P, device=device)) * (2 * math.pi * founder_mode / P)
        template = angle.cos()

    def objectives():
        z = model(x)
        clean = F.cross_entropy(z, y)
        distill = z.new_zeros(())
        spectral = z.new_zeros(())
        if indices is not None:
            log_p = (z[indices] / temperature).log_softmax(-1)
            distill = F.kl_div(log_p, q, reduction="batchmean") * temperature ** 2
        if template is not None:
            spectral = 1 - F.cosine_similarity(z - z.mean(1, keepdim=True), template).mean()
        return clean, distill, spectral

    def update():
        optimizer.zero_grad(set_to_none=True)
        clean, distill, spectral = objectives()
        loss = clean + config["beta"] * distill + config["founder_penalty"] * spectral
        if config.get("l2", 0):
            loss = loss + config["l2"] * sum(p.square().sum() for p in model.parameters())
        loss.backward()
        optimizer.step()

    curve = []
    measurements = set(range(0, steps + 1, config["log_every"])) | {steps}
    landmarks = {round(steps * fraction) for fraction in (0, .1, .25, .5, .75, 1)}
    measurements |= landmarks
    gradient_probes = 0

    def measure(step):
        nonlocal gradient_probes
        with torch.no_grad():
            zt = model(x)
            zv = model(xv)
            values = torch.stack([F.cross_entropy(zt, y), F.cross_entropy(zv, yv),
                                  (zt.argmax(1) == y).float().mean(),
                                  (zv.argmax(1) == yv).float().mean()])
            row = dict(zip(("train_loss", "val_loss", "train_acc", "val_acc"), values.tolist()))
        row["step"] = step
        if on_checkpoint and step in landmarks:
            on_checkpoint(step, model)
        if config.get("gradient_diagnostics") and step in landmarks and packet:
            clean, distill, _ = objectives()
            params = tuple(model.parameters())
            clean_grad = torch.cat([v.flatten() for v in torch.autograd.grad(clean, params, retain_graph=True)])
            distill_grad = torch.cat([v.flatten() for v in torch.autograd.grad(distill, params)])
            row["gradient_cosine"] = float(F.cosine_similarity(clean_grad, distill_grad, dim=0))
            row["gradient_ratio"] = float(config["beta"] * distill_grad.norm() / clean_grad.norm().clamp_min(1e-12))
            row["distill_loss"] = float(distill.detach())
            gradient_probes += 1
        curve.append(row)

    measure(0)
    graph = None
    if graph_enabled:
        warmup = torch.cuda.Stream()
        warmup.wait_stream(torch.cuda.current_stream())
    for step in range(1, steps + 1):
        if graph_enabled and step <= 3:
            with torch.cuda.stream(warmup):
                update()
            torch.cuda.current_stream().wait_stream(warmup)
        elif graph_enabled:
            if graph is None:
                optimizer.zero_grad(set_to_none=True)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    update()
            graph.replay()
        else:
            update()
        if step in measurements:
            measure(step)

    if gpu:
        torch.cuda.synchronize(device)
    reached = next((r["step"] for r in curve if r["val_acc"] >= .90), None)
    memorized = next((r["step"] for r in curve if r["train_acc"] >= .95 and r["val_acc"] <= .60), None)
    grokked = memorized is not None and reached is not None and reached - memorized >= .1 * steps
    auc = sum((b["step"] - a["step"]) * (a["val_acc"] + b["val_acc"]) / 2
              for a, b in zip(curve, curve[1:])) / steps
    return model, {"initialization_sha256": initial, "empty_optimizer_on_entry": optimizer_empty,
                   "updates": steps, "train_examples": steps * len(x), "train_tokens": steps * len(x) * 3,
                   "auxiliary_target_examples": 0 if q is None else steps * len(q),
                   "diagnostic_forward_examples": len(curve) * (len(x) + len(xv)) + gradient_probes * len(x),
                   "diagnostic_backward_examples": 2 * gradient_probes * len(x),
                   "approx_training_flops": 6 * steps * len(x) * model.flops_coefficients(),
                   "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if gpu else None,
                   "seconds": perf_counter() - start, "curve": curve, "val_accuracy_auc": auc,
                   "first_val_90_step": reached, "grokking_rule_passed": grokked,
                   "policy": {"lr": lr, "lr_scale": lr_scale, "temperature": temperature}}

