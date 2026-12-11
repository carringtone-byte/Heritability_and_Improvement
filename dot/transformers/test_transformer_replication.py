"""Fast forward and transmission invariants, independent of training results."""
import math, unittest
import torch
from transformer_calibration import ArithmeticTransformer, split
from transformer_e1 import handoff, shuffle, project, basis, label, P

class TestTransformer(unittest.TestCase):
    def test_attention_equals_explicit(self):
        torch.manual_seed(314)
        model=ArithmeticTransformer(P,24,4)
        xy=torch.tensor([[1,3],[2,2],[7,4],[0,30]])
        E=model.E
        e=E[torch.cat((xy,torch.full((len(xy),1),P)),1)]
        q=model.q(e[:,2:]).reshape(-1,1,4,6).transpose(1,2)
        k,v=model.kv(e).reshape(-1,3,2,4,6).unbind(2)
        k=k.transpose(1,2);v=v.transpose(1,2)
        a=((q@k.transpose(-2,-1))/math.sqrt(6)).softmax(-1)@v
        z=model.o(a.transpose(1,2).reshape(-1,24))+E[-1]
        torch.testing.assert_close(model(xy),model.u(z+model.b(model.a(z).relu())),atol=3e-7,rtol=1e-5)
        torch.testing.assert_close(model(xy),model(xy.flip(-1)),atol=3e-7,rtol=1e-5)
    def test_grouped_holdout_and_packet(self):
        tr,va,te=split(P,7151,.8)
        a,b,c=[set(map(tuple,x.tolist())) for x in (tr,va,te)]
        self.assertFalse(a&b or a&c or b&c)
        self.assertEqual(len(a|b|c),P*(P+1)//2)
        h=handoff(tr)
        self.assertTrue(set(map(tuple,h.tolist()))<=a)
        self.assertEqual(len(set(label(h,P).tolist())),5)
    def test_matched_shuffle_and_founder_projection(self):
        torch.manual_seed(31)
        z=torch.randn(5,P).softmax(-1);y=torch.tensor([1,3,4,5,7])
        q=shuffle(z,y,88)
        r=torch.arange(5)
        self.assertTrue(torch.equal(z[r,y],q[r,y]))
        self.assertTrue(torch.equal(z.sort().values,q.sort().values))
        m=ArithmeticTransformer(P,24)
        saved=m.E[P].clone()
        project(m,7)
        b=basis(7,m.E)
        torch.testing.assert_close(m.E[:P],b@(b.T@m.E[:P]),atol=2e-7,rtol=1e-5)
        self.assertTrue(torch.equal(m.E[P],saved))
if __name__=='__main__':unittest.main()
