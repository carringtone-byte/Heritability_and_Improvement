import unittest, torch
from run_rsi_v2 import Batched, get_split, modes, remove, packet_shuffle
class Tests(unittest.TestCase):
    def test_orbit_split(self):
        tr,te,h=get_split(31,123,torch.device('cpu'),.75)
        a,b={tuple(sorted(x)) for x in tr.tolist()},{tuple(sorted(x)) for x in te.tolist()}
        self.assertFalse(a&b)
        self.assertEqual(len(a|b),31*32//2)
        self.assertEqual(len(set((h.sum(-1)%31).tolist())),5)
        self.assertTrue({tuple(x) for x in h.tolist()}<a)
    def test_matched(self):
        a=Batched(31,[122,122,123],'cpu','square')
        for parameter in a.parameters():
            self.assertTrue(torch.equal(parameter[0],parameter[1]))
        x=torch.tensor([[3,9],[10,11],[6,2]])
        y=a(x)
        # Separate CPU batch lanes can differ by a few float32 rounding steps.
        torch.testing.assert_close(y[0],y[1],rtol=0,atol=1e-6)
        torch.testing.assert_close(y,a(x.flip([1])),rtol=1e-5,atol=1e-6)
        self.assertFalse(torch.equal(y[0],y[2]))
    def test_projection(self):
        r=torch.randn(2,32,48)
        m1=modes(31,1,'cpu'); m7=modes(31,7,'cpu')
        q=remove(r,31,7)
        self.assertLess(float((m7.T@q[:,:31]).abs().max()),3e-6)
        torch.testing.assert_close(m1.T@q[:,:31],m1.T@r[:,:31],rtol=1e-5,atol=2e-6)
        self.assertTrue(torch.equal(r[:,31],q[:,31]))
    def test_shuffle(self):
        x=torch.softmax(torch.randn(5,31),dim=-1); t=torch.tensor([0,3,7,9,15])
        y=packet_shuffle(x,t,542)
        self.assertTrue(torch.equal(y.sort().values,x.sort().values))
        self.assertTrue(torch.equal(y[torch.arange(5),t],x[torch.arange(5),t]))
        self.assertFalse(torch.equal(x,y))
if __name__=='__main__':unittest.main()
