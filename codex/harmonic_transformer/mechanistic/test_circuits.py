import numpy as np
import pytest
import torch

from mechanistic.circuits import FREQUENCY_PAIRS, attention_controls, bilinear, grid_fourier, native_routes, scores, transformer
from mechanistic.replay import as_probabilities, match_entropy, phase_swap
from src.data import P, answers, operands, split
from src.model import ArithmeticTransformer, BilinearArithmetic, HarmonicTransformer
from src.packet import entropy
from src.train import tensors


@pytest.mark.parametrize("task", ("add", "sub"))
def test_grid_and_native_basis(task):
    ids = np.arange(P*P)
    y = answers(ids, task)
    spectrum = grid_fourier(np.cos((y[:, None] - np.arange(P))*(2*np.pi*7/P)), task)
    assert abs(spectrum["correct_fraction"] - 1.) < 1e-10


def test_causal_and_transformer_tail_reconstruction():
    torch.set_num_threads(1)
    train, val, _ = split(333)
    x, y = tensors(np.arange(P*P), torch.device("cpu"))
    with torch.inference_mode():
        model = BilinearArithmetic().eval()
        logits, trace = model(x, trace=True)
        actual = bilinear(model, trace, logits, y, torch.as_tensor(val), "add", 1)
        assert actual["reconstruction_max"] < 2e-6
        assert actual["fourier_factorization_max"] < 2e-6
        assert len(actual["heldout"]["remove_pair"]) == len(FREQUENCY_PAIRS) == 105
        base = ArithmeticTransformer(width=16, hidden=24).eval()
        logits, trace = base(x, trace=True)
        actual = transformer(base, trace, y, torch.as_tensor(train), torch.as_tensor(val),
                             x.numpy(), 123)
        for site in actual.values():
            np.testing.assert_allclose(site["base"], scores(logits, y, torch.as_tensor(val)), atol=1e-6)
            assert len(site["remove_energy_matched_random"]) == 15


def test_replay_invariants():
    y = np.arange(P)
    z = np.cos((np.arange(P)[None, :] - y[:, None])*(2*np.pi/P))
    q = as_probabilities(z)
    moved = phase_swap(q, y, 1)
    np.testing.assert_allclose(np.sort(q), np.sort(moved))
    np.testing.assert_allclose(np.diag(q), np.diag(moved))
    np.testing.assert_allclose(phase_swap(moved, y, 7), q)
    np.testing.assert_allclose(entropy(match_entropy(z, entropy(q))), entropy(q), atol=1e-8)


def test_attention_control_and_native_decomposition():
    torch.set_num_threads(1)
    device = torch.device("cpu")
    net = HarmonicTransformer()
    x, y = tensors(np.arange(P*P), device)
    train, val, _ = (torch.as_tensor(ids) for ids in split(311))
    with torch.inference_mode():
        z, trace = net(x, trace=True)
        exact = native_routes(net, trace, z, y, val, "add", 1)
        stats = attention_controls(net, x, z, trace, y, val)
        assert exact["reconstruction_max"] < 1e-5
        assert stats["attention_reconstruction_max"] < 1e-5
        fitted = transformer(net, trace, y, train, val, x.numpy(), 8)
        for row in fitted.values():
            np.testing.assert_allclose(row["base"], scores(z,y,val), atol=1e-6)
