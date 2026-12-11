"""Regression checks for the confirmatory Transformer architecture."""
import torch

from src.model import HarmonicTransformer


def test_attention_weights_are_trainable_and_used():
    torch.manual_seed(2)
    model = HarmonicTransformer()
    pair = torch.tensor([[1, 6], [4, 22], [17, 2], [6, 6]])
    logits, sites = model(pair, trace=True)
    assert logits.shape == (4, 31)
    assert set(sites) == {"attention", "pre", "mlp", "final"}
    logits.square().mean().backward()
    assert model.query_projection.grad.norm() > 0
    assert model.key_projection.grad.norm() > 0
    altered = model(pair, intervention=("attention", torch.zeros_like))
    assert not torch.allclose(logits, altered)
    for layer in ("attention", "mlp", "final"):
        reconstructed = model(pair, intervention=(layer, lambda x: x))
        torch.testing.assert_close(reconstructed, logits)
