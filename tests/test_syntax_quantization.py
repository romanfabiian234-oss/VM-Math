import unittest
import numpy as np
try:
    import torch
except ImportError:
    torch=None
if torch is not None:
    from syntax_quantization import dequant

@unittest.skipIf(torch is None,"optional CPU torch dependency")
class SyntaxQuantTest(unittest.TestCase):
    def test_quantization_keeps_dtype_and_zero(self):
        q=np.array([0.,-1.,1.],dtype=np.float32)
        self.assertEqual(dequant(q,8).dtype,np.float32)
        self.assertTrue(np.allclose(dequant(q,4),q))
        self.assertEqual(dequant(q,8)[0],0)
