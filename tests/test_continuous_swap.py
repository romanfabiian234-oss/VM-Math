import unittest
try:
    import torch
except ImportError:
    torch=None
if torch is not None:
    from continuous_swap import panel,Update,score

@unittest.skipIf(torch is None,"optional CPU torch dependency")
class ContinuousSwapTest(unittest.TestCase):
    def test_exact_transfer_on_noninteger_values(self):
        m=Update(False)
        with torch.no_grad():
            m.net.weight.copy_(torch.tensor([[0.,1.]]))
            m.net.bias.zero_()
        a=panel(241,12,(7,9),(9,12),-17,19,8)
        self.assertEqual(score(m,a,False)["value_exact_all"],12)
        self.assertLess(score(m,a,True)["value_exact_all"],12)
