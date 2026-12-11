import math

import numpy as np
import pytest
import torch

from evaluation.metrics import energy, geometry, measure, random_controls, relative, subspaces
from src.data import P, answers, dump, handoff, operands, seed, split, training_view
from src.model import fingerprint
from src.packet import HEADER, control, decode, encode, entropy
from src.protocol import seeds
from src.train import fit, setup, tensors


def test_characters_and_automorphism():
    ids = np.arange(P * P)
    pairs = operands(ids)
    y = answers(ids)
    for k in range(1, P):
        character = np.exp(2j * np.pi * k * np.arange(P) / P)
        np.testing.assert_allclose(character[pairs[:, 0]] * character[pairs[:, 1]], character[y], atol=1e-12)
    np.testing.assert_array_equal((7 * pairs).sum(1) % P, 7 * y % P)
    np.testing.assert_array_equal(answers(ids, "sub"), (pairs[:, 0] - pairs[:, 1]) % P)


@pytest.mark.parametrize("k", [1, 7, 24, 30])
def test_fourier_phase_and_parseval(k):
    y = np.arange(P)
    z = np.cos(2 * np.pi * k * (np.arange(P)[None, :] - y[:, None]) / P + np.pi / 3)
    result = geometry(z, y)
    assert result["spectrum"][min(k, P - k) - 1] == pytest.approx(1.)
    assert result["aligned_projection"][min(k, P - k) - 1] == pytest.approx(.5 / math.sqrt(2))
    assert sum(result["power"]) == pytest.approx(np.mean(np.sum(relative(z, y)**2, axis=1)))
    assert geometry(z * 0, y)["contrast"] is None


def test_grouped_data_and_training_view(tmp_path):
    data = split(seed("test"))
    assert [len(d) for d in data] == [507, 228, 226]
    assert len(set(np.concatenate(data))) == P * P
    for ids in data:
        assert set(answers(ids)) == set(answers(ids, "sub")) == set(range(P))
        pairs = operands(ids)
        assert set(ids) == set(pairs[:, 1] * P + pairs[:, 0])
    chosen = handoff(data[0], seed("packet"))
    assert len(set(answers(np.asarray(chosen[:5])))) == 5
    assert set(chosen) <= set(data[0])
    path = tmp_path / "data.json"
    dump(path, {"train": [], "validation": [], "handoff": [], "subtraction_handoff": [], "test": []})
    with pytest.raises(ValueError):
        training_view(path)


@pytest.mark.parametrize("bits", [2, 4, 8, 32])
def test_codec(bits):
    ids = np.asarray([1, 2, 3, 4, 5])
    probabilities = np.random.default_rng(440).dirichlet(np.ones(P), len(ids))
    shuffled = control(probabilities, ids, "shuffle", 908)
    np.testing.assert_array_equal(np.sort(shuffled), np.sort(probabilities))
    np.testing.assert_allclose(entropy(shuffled), entropy(probabilities))
    np.testing.assert_array_equal(shuffled.argmax(1), probabilities.argmax(1))
    np.testing.assert_array_equal(shuffled[np.arange(len(ids)), ids], probabilities[np.arange(len(ids)), ids])
    raw = encode(ids, shuffled, bits, 2)
    assert raw == encode(ids, shuffled, bits, 2)
    assert len(raw) == HEADER.size + 2 * len(ids) + math.ceil(len(ids) * P * bits / 8)
    received, decoded, temp = decode(raw)
    np.testing.assert_array_equal(received, ids)
    np.testing.assert_allclose(decoded.sum(1), 1., atol=1e-7)
    assert temp == 2
    with pytest.raises(ValueError):
        decode(raw + b"?")


def test_independent_schedule():
    one = seeds("E1", "pilot", 0, 10)
    assert one == seeds("E1", "pilot", 0, 10)
    other = [seeds("E1", "confirmation", 0, 10), seeds("E2", "pilot", 0, 10)]
    assert len(set(one["generation"])) == 11
    assert not any(set(one["generation"]) & set(s["generation"]) for s in other)


def test_signal_and_energy_calibration():
    ids = np.arange(P * P)
    pair, y = operands(ids), answers(ids)
    angle = 2 * np.pi * y / P
    nuisance = np.random.default_rng(31).normal(size=(len(y), 4))
    h = np.column_stack([np.cos(angle), np.sin(angle), nuisance])
    mean, bases = subspaces(h, pair, y, (1, 7))
    basis = bases[1]
    assert basis.shape[1] == 2
    assert np.linalg.norm(basis[:2]) > 1.40
    random, matched = random_controls(h - mean, basis, np.random.default_rng(7))
    assert random.shape[1] == matched.shape[1] == 2
    assert energy(h - mean, matched) == pytest.approx(energy(h - mean, basis))


def test_three_fits_and_fresh_child_objective():
    device = setup("cpu")
    config = {"architecture": {"width": 16, "hidden": 24, "heads": 2},
              "steps": 4, "log_every": 2, "lr": .002, "weight_decay": 1.,
              "temperature": 2., "beta": .5, "founder_penalty": 1.}
    train, val, _ = split(seed("smoke", "split"))
    ids = np.asarray(handoff(train, seed("smoke", "handoff"))[:5])
    data = {"train": train, "validation": val}
    founder, f = fit(data, config, device, seed("smoke", 0), founder_mode=1)
    founder.eval()
    with torch.no_grad():
        q = (founder(tensors(ids, device)[0]) / 2).softmax(1).numpy()
    child_seed = seed("smoke", 1)
    soft = encode(ids, q, 32, 2)
    hard = encode(ids, control(q, ids, "hard", 5), 32, 2)
    child, left = fit(data, config, device, child_seed, soft)
    control_child, right = fit(data, config, device, child_seed, hard)
    replay, _ = fit(data, config, device, child_seed, soft)
    assert f["initialization_sha256"] != left["initialization_sha256"] == right["initialization_sha256"]
    assert all(row["empty_optimizer_on_entry"] and row["updates"] == 4 for row in (f, left, right))
    assert left["train_examples"] == right["train_examples"] == 4 * len(train)
    assert left["auxiliary_target_examples"] == right["auxiliary_target_examples"] == 20
    state = fingerprint(child)
    assert state == fingerprint(replay) != fingerprint(control_child)
    measure(child, tensors(train, device), tensors(val, device), 1)
    assert not child.training
    assert fingerprint(child) == state



@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_cuda_graph_matches_eager_updates():
    device = setup("cuda")
    config = {"architecture": {"width": 16, "hidden": 24, "heads": 2},
              "steps": 25, "log_every": 5, "lr": .002, "weight_decay": 1.,
              "temperature": 2., "beta": .5, "founder_penalty": 1.}
    train, val, _ = split(seed("graph-parity"))
    data = {"train": train, "validation": val}
    eager, er = fit(data, {**config, "cuda_graph": False}, device, 416, founder_mode=1)
    graph, gr = fit(data, {**config, "cuda_graph": True}, device, 416, founder_mode=1)
    assert er["updates"] == gr["updates"] == 25
    for left, right in zip(eager.parameters(), graph.parameters()):
        torch.testing.assert_close(left, right, atol=1e-5, rtol=1e-4)
