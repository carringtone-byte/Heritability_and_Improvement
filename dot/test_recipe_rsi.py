import unittest
import numpy as np
import torch
from run_recipe_rsi import split,distinct_packet,promote,choose_proposal,vector_adam
from run_rsi_v4 import Batched

class Check(unittest.TestCase):
    def test_paired_adam(self):
        m=Batched(31,[99,99],'cpu','bilinear')
        ref=Batched(31,[99],'cpu','bilinear')
        for parameter in m.w:
            self.assertTrue(torch.equal(parameter[0],parameter[1]))
        op=torch.optim.Adam(ref.parameters(),lr=.006,weight_decay=.003,betas=(.9,.98))
        x=torch.tensor([[0,1],[3,4],[6,8]])
        mom=[torch.zeros_like(x) for x in m.w];var=[torch.zeros_like(x) for x in m.w]
        for step in range(1,7):
            m.zero_grad(set_to_none=True);m(x).square().sum().backward()
            vector_adam(m,torch.tensor([.006,.006]),torch.tensor([.003,.003]),step,mom,var)
            op.zero_grad(set_to_none=True);ref(x).square().sum().backward();op.step()
        for a,b in zip(m.w,ref.w):
            # Allow float32 rounding across lanes; keep the separate Adam reference check.
            torch.testing.assert_close(a[0],a[1],rtol=0,atol=2e-7)
            torch.testing.assert_close(a[0],b[0],rtol=1e-5,atol=2e-7)
    def test_recipe_and_gate(self):
        xx,t,v,e=split(163319)
        assert {tuple(sorted(x)) for x in t.tolist()}.isdisjoint({tuple(sorted(x)) for x in v.tolist()+e.tolist()})
        z=np.arange(len(xx)*31).reshape(-1,31).astype(float)
        rec=(2,2,distinct_packet(xx,np.arange(len(xx))))
        for arm in ('adaptive','local_random','global_random','frozen_search'):
            got=choose_proposal(z if arm in ('adaptive','frozen_search') else None,arm,1,123,xx,rec)
            self.assertEqual(len(set(xx[list(got[2])].sum(-1)%31)),5)
        self.assertEqual(promote((.4,2,.2,.2),(.5,1,.5,.5)),1)
        self.assertEqual(promote((.4,2,.2,.2),(.5,1,-.1,.5)),0)
        self.assertEqual(promote((.4,2,.2,.2),(.3,1,.5,.5)),0)
if __name__=='__main__':unittest.main()
