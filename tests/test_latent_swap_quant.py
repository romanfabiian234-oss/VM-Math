import unittest
import numpy as np
try:
    import torch
except ImportError:
    torch=None
if torch is not None:
    from latent_swap_quant import compact

@unittest.skipIf(torch is None,"optional CPU torch dependency")
class SwapQuantTest(unittest.TestCase):
    def test_nominal_payload_and_zero_preservation(self):
        a=np.array([-4.,-1.,0.,2.,3.],np.float32)
        q,n=compact(a,"int4")
        self.assertEqual(n,7)
        self.assertEqual(q.dtype,np.float32)
        self.assertEqual(q[2],0.)
        self.assertLessEqual(max(abs(q-a)),4./14+1e-6)
