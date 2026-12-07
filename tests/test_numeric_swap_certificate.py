import unittest
try:
    import torch
except ImportError:
    torch=None
if torch is not None:
    from continuous_swap import Update
    from numeric_swap_certificate import make,verify,nearest

@unittest.skipIf(torch is None,"optional CPU torch dependency")
class NumericSwapCertTest(unittest.TestCase):
    def test_exact_rule_proves_all_episodes(self):
        m=Update(False)
        with torch.no_grad():
            m.net.weight.copy_(torch.tensor([[0.,1.]]))
            m.net.bias.zero_()
        r=verify(m,make(24,8,(7,9),(3,15),True))
        self.assertEqual(r["proved"],8)
        self.assertEqual(r["proof_or_exact_fallback"],8)

    def test_ignore_pad_value(self):
        p=torch.tensor([[.1]])
        x=torch.tensor([[1.,.1]])
        self.assertEqual(float(nearest(p,x,torch.tensor([[True,False]])).item()),1.)
