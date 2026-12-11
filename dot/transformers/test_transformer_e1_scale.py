"""CPU parity for FFT metric, independent of chunk boundary and founder projection."""
import torch
from transformer_calibration import ArithmeticTransformer, split
from transformer_e1 import evaluate as dense
from transformer_e1_scale import evaluate, project

torch.set_num_threads(2)
torch.manual_seed(69113)
m=ArithmeticTransformer(31,24,4,'relu')
x=split(31,1291,.8)[0][:141]
for k in (None,1,7):
    if k is not None:
        torch.manual_seed(69113)
        m=ArithmeticTransformer(31,24,4,'relu')
        project(m,k)
    ref=dense(m,x,full=True)
    for n in (1,23,512):
        got=evaluate(m,x,full=True,chunk=n)
        for key in ('spectral','causal','accuracy','ce','probability_marker'):
            assert abs(got[key]-ref[key])<1e-6,(key,got[key],ref[key])
        for key in ('powers','head_ce_delta'):
            torch.testing.assert_close(torch.tensor(got[key]),torch.tensor(ref[key]),atol=1e-6,rtol=1e-4)
        assert got['correct']==ref['correct']
print("Dense vs FFT metrics agree, three models by three batch sizes.")
