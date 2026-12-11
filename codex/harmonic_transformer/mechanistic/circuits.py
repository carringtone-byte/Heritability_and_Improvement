"""Exact bilinear paths and fitted transformer interventions."""
import itertools

import numpy as np
import torch

from src.data import P

K = (P - 1) // 2
FREQUENCY_PAIRS = tuple(itertools.combinations(range(K), 2))


def rounded(value):
    return np.asarray(value).round(8).tolist()


def scores(logits, y, indices=None):
    if indices is not None:
        logits, y = logits[..., indices, :], y[indices]
    targets = y.expand(logits.shape[:-1]).unsqueeze(-1)
    correct = logits.gather(-1, targets).squeeze(-1)
    loss = (logits.logsumexp(-1) - correct).mean(-1)
    hit = (logits.argmax(-1) == y).float().mean(-1)
    centered = correct.mean(-1) - logits.mean((-2, -1))
    return torch.stack((hit, loss, centered), dim=-1).cpu().numpy()


def frequency_power(values, y):
    values = np.asarray(values, dtype=np.float64)
    aligned = np.take_along_axis(values, (y[:, None] + np.arange(P)) % P, axis=-1)
    fft = np.fft.rfft(aligned, axis=-1, norm="ortho")[:, 1:]
    power = (2 * abs(fft) ** 2).mean(0)
    coherent = 2 * abs(fft.mean(0)) ** 2
    return {"power": rounded(power), "coherent_power": rounded(coherent),
            "fraction": rounded(power / power.sum()) if power.sum() > 1e-20 else None,
            "phase_real": rounded(fft.mean(0).real), "phase_imag": rounded(fft.mean(0).imag)}


def grid_fourier(logits, task):
    grid = logits.reshape(P, P, P).astype(np.float64)
    grid -= grid.mean(-1, keepdims=True)
    fft = np.fft.fftn(grid, norm="ortho")
    sign = 1 if task == "add" else -1
    modes = np.arange(1, K+1)
    power = abs(fft) ** 2
    def section(b_sign):
        return 2 * power[modes, b_sign * modes % P, -modes % P]
    total = float(power.sum())
    return {"correct_diagonal_power": rounded(section(sign)),
            "other_operation_diagonal_power": rounded(section(-sign)),
            "total": total,
            "correct_fraction": float(section(sign).sum() / max(total, 1e-20)),
            "other_operation_fraction": float(section(-sign).sum() / max(total, 1e-20))}


def path_transfer(paths):
    """Output Fourier frequencies carried by each real input-frequency channel."""
    centered = paths - paths.mean(-1, keepdims=True)
    coeff = np.fft.rfft(centered, norm="ortho", axis=-1)[..., 1:]
    return rounded((2 * abs(coeff) ** 2).mean(axis=1))


def batched_scores(parts, base, labels, holdout, combine, batch=12):
    values = []
    for indices in combine:
        delta = sum(parts[i] for i in indices)
        values.append(base - delta)
        if len(values) % batch == 0:
            yield scores(torch.stack(values), labels, holdout)
            values.clear()
    if values:
        yield scores(torch.stack(values), labels, holdout)


def subset_sizes(parts, logits, y, hold, mode):
    base = scores(logits, y, hold)
    one = np.concatenate(list(batched_scores(parts, logits, y, hold, [(i,) for i in range(K)])), axis=0)
    pair = np.concatenate(list(batched_scores(parts, logits, y, hold, FREQUENCY_PAIRS)), axis=0)
    bias = logits - parts.sum(0)
    only = scores(bias + parts, y, hold)
    interaction = [pair[j, 1] - one[a, 1] - one[b, 1] + base[1]
                   for j, (a, b) in enumerate(FREQUENCY_PAIRS)]
    ordering = np.argsort(-(one[:, 1] - base[1]), kind="stable")
    if mode in (1, 7):
        designated = mode - 1
    else:
        designated = int(ordering[0])
    random = np.roll(np.arange(K), designated + 1)
    removal_sets = [ordering, random]
    curves = []
    for order in removal_sets:
        curves.append(scores(logits - parts[order].cumsum(0), y, hold))
    return {"remove_one": rounded(one), "only_one": rounded(only), "remove_pair": rounded(pair),
            "pair_loss_interaction": rounded(interaction), "diagnostic_order": ordering.tolist(),
            "diagnostic_curve": rounded(curves[0]), "cyclic_order": random.tolist(),
            "cyclic_curve": rounded(curves[1]), "ordering_caveat": "Diagnostic order is ranked on holdout."}


def native_routes(model, trace, logits, y, hold, task, mode):
    n = len(logits)
    hidden = trace["final"].reshape(n, K, -1)
    readout = model.readout.weight.reshape(P, K, -1)
    paths = torch.einsum("nki,cki->knc", hidden, readout)
    reconstructed = paths.sum(0) + model.readout.bias
    error = float((logits - reconstructed).abs().max())
    if error > 2e-4:
        raise ValueError(f"Grouped readout failed reconstruction: {error}")
    ids = torch.arange(P * P, device=y.device)
    s = (ids // P + ids % P) % P
    d = (ids // P - ids % P) % P
    correct = s if task == "add" else d
    other = d if task == "add" else s
    dtype = paths.dtype
    # Uniform (sum,difference) coordinates give a two-way orthogonal
    # decomposition into two main effects plus their interaction.
    sum_parts = torch.einsum("knc,nx->kxc", paths, torch.nn.functional.one_hot(correct, P).to(dtype)) / P
    difference_parts = torch.einsum("knc,nx->kxc", paths, torch.nn.functional.one_hot(other, P).to(dtype)) / P
    correct_paths = sum_parts[:, correct]
    other_paths = difference_parts[:, other]
    path_mean = paths.mean(1, keepdim=True)
    interaction = paths - correct_paths - other_paths + path_mean
    decomposition_error = float(interaction.abs().max())
    interaction_energy = interaction.square().mean((1, 2))
    mode_energy = ((correct_paths - path_mean)**2).mean((1, 2))
    other_energy = ((other_paths - path_mean)**2).mean((1, 2))
    moved = correct_paths[:, (correct + 1) % P]
    patch_logits = logits + sum_parts[:, (correct + 1) % P] - correct_paths
    counterfactual = scores(patch_logits, (y+1) % P, hold)
    random_patch = scores(logits + other_paths[:, (torch.arange(n, device=y.device) + 1) % n] - other_paths,
                          (y+1) % P, hold)
    patch_all = scores(logits + (moved - correct_paths).sum(0), (y+1) % P, hold)
    path_data = {"heldout": subset_sizes(paths, logits, y, hold, mode),
                 "correct_branch_energy": rounded(mode_energy.cpu()),
                 "other_branch_energy": rounded(other_energy.cpu()),
                 "interaction_energy": rounded(interaction_energy.cpu()),
                 "target_only_scores": rounded(scores(logits - (other_paths-path_mean+interaction).sum(0), y, hold)),
                 "other_only_scores": rounded(scores(logits - (correct_paths-path_mean+interaction).sum(0), y, hold)),
                 "correct_branch_remove_one": rounded(scores(logits - correct_paths + path_mean, y, hold)),
                 "other_branch_remove_one": rounded(scores(logits - other_paths + path_mean, y, hold)),
                 "output_transfer": path_transfer(correct_paths.cpu().numpy()),
                 "other_output_transfer": path_transfer(other_paths.cpu().numpy()),
                 "patch_sum_plus_one": rounded(counterfactual), "patch_other_sham": rounded(random_patch),
                 "patch_sum_plus_one_all": rounded(patch_all),
                 "reconstruction_max": error, "fourier_factorization_max": decomposition_error}
    return path_data


def bilinear(model, trace, logits, y, hold, task, mode):
    result = native_routes(model, trace, logits, y, hold, task, mode)
    if result["fourier_factorization_max"] > 2e-4:
        raise ValueError("Unexpected high interaction residual in bilinear model")
    return result


def characters(labels):
    z = labels[:, None] * np.arange(1, K+1) * (2 * np.pi / P)
    return np.stack([np.cos(z), np.sin(z)], axis=-1).reshape(len(labels), -1)


def transformer_fit(aux, y, train):
    operands = np.eye(P)
    design = np.column_stack([np.ones(P*P), operands[aux[:, 0]], operands[aux[:, 1]], characters(y)])
    features = design[train]
    return np.linalg.solve(features.T @ features + .001 * np.eye(features.shape[1]), features.T)[-2*K:]


def transformer(model, trace, y, train, hold, pair, key):
    yn = y.cpu().numpy()
    training = train.cpu().numpy()
    regression = transformer_fit(pair, yn, training)
    rng = np.random.default_rng(key)
    result = {}
    forward = model.readout
    hres = trace["attention"][hold]

    def activation(pre):
        return pre.square() if model.activation == "square" else pre.relu()

    if hasattr(model,"hidden_pre"):
        def grouped(function, h):
            return function(h.reshape(-1, K, 8)).reshape_as(h)

        def ff(h):
            return grouped(model.hidden_out, h)

        tails = {"attention": lambda h: forward(h + ff(grouped(model.hidden_pre, h).square())),
                 "pre": lambda h: forward(hres + ff(h.square())),
                 "mlp": lambda h: forward(hres + ff(h)), "final": forward}
    else:
        tails = {"attention": lambda h: forward(h + model.mlp_out(activation(model.mlp_in(h)))),
                 "pre": lambda h: forward(hres + model.mlp_out(activation(h))),
                 "mlp": lambda h: forward(hres + model.mlp_out(h)), "final": forward}
    for site, tail in tails.items():
        activations = trace[site]
        fit = activations[train].cpu().numpy().astype(np.float64)
        mean = activations[train].mean(0)
        coeff = (regression @ fit).reshape(K, 2, -1).transpose(0, 2, 1)
        basis, singular, _ = np.linalg.svd(coeff, full_matrices=False)
        mask = singular > np.maximum(1e-10, singular[:, :1] * 1e-7)
        basis *= mask[:, None, :]
        random_basis, _ = np.linalg.qr(rng.normal(size=basis.shape))
        random_basis *= mask[:, None, :]
        def project(activation, matrix):
            b = torch.as_tensor(matrix, device=y.device, dtype=activation.dtype)
            return torch.einsum("nd,kdc,kmc->knm", activation - mean, b, b)
        centered = activations[hold]
        direction = project(centered, basis)
        random = project(centered, random_basis)
        fit_power = project(activations[train], basis).square().sum(-1).mean(-1)
        random_power = project(activations[train], random_basis).square().sum(-1).mean(-1)
        scale = (fit_power / random_power.clamp_min(1e-20)).sqrt()
        result[site] = {"base": rounded(scores(tail(centered), y[hold])),
                        "remove_one": rounded(scores(tail(centered - direction), y[hold])),
                        "only_one": rounded(scores(tail(mean + direction), y[hold])),
                        "remove_energy_matched_random": rounded(scores(tail(centered-random*scale[:,None,None]), y[hold])),
                        "heldout_projection_energy": rounded(direction.square().sum(-1).mean(-1).cpu()),
                        "fit_rank": mask.sum(1).tolist()}
    return result


def attention_controls(model, pair, logits, trace, labels, hold):
    """Recompute interventions through the trained Transformer forward tail."""
    orbit = model.orbit[pair]
    query = torch.einsum("kd,kdi->ki",model.query_token,model.query_projection)
    keys = torch.einsum("ntki,kij->ntkj",orbit,model.key_projection)
    raw = (keys * query).sum(-1) / np.sqrt(2.)
    positional = model.position_bias.T
    weights = (model.attention_scale * (raw + positional)).softmax(dim=1)
    roles = (model.attention_scale * positional).softmax(dim=0)
    values = torch.einsum("ntki,ktid->ntkd",orbit,model.slots + .10 * model.value_delta)

    def tail(w):
        weighted = (w[..., None] * values).sum(1)*2.
        residual = model.query_token + weighted + .10 * torch.einsum(
            "nkd,kde->nke",weighted,model.attention_delta)
        return model.readout((residual+model.hidden_out(model.hidden_pre(residual).square())).flatten(1))

    factual = tail(weights)
    error = float((factual-logits).abs().max())
    if error > 2e-4:
        raise ValueError(f"Attention reconstruction failed: {error}")
    return {"uniform": rounded(scores(tail(torch.full_like(weights,.5)),labels,hold)),
            "position_only": rounded(scores(tail(roles[None]),labels,hold)),
            "no_attention": rounded(scores(tail(torch.zeros_like(weights)),labels,hold)),
            "no_ffn_output": rounded(scores(model.readout(trace["attention"]),labels,hold)),
            "head_left_attention_std": rounded(weights[hold,0].std(0).cpu()),
            "attention_reconstruction_max":error}
