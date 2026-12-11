import numpy as np
import pytest
import torch

from src.data import split
from src.train import fit, setup, tensors


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_transformer_cuda_graph_functional_parity():
    device = setup("cuda")
    config = {"architecture":{"kind":"harmonic_transformer","attention_scale":.12},
              "steps":25,"log_every":5,"lr":.012,"weight_decay":.15,
              "temperature":2.,"beta":.5,"founder_penalty":2.}
    train,val,_ = split(416)
    data = {"train":train,"validation":val}
    eager, er = fit(data,{**config,"cuda_graph":False},device,611,founder_mode=1)
    captured, cr = fit(data,{**config,"cuda_graph":True},device,611,founder_mode=1)
    assert er["updates"] == cr["updates"] == 25
    assert er["initialization_sha256"] == cr["initialization_sha256"]
    x, _ = tensors(np.arange(31**2),device)
    with torch.inference_mode():
        torch.testing.assert_close(eager(x),captured(x),atol=.001,rtol=.0002)
    assert abs(er["curve"][-1]["val_loss"]-cr["curve"][-1]["val_loss"]) < .0001
