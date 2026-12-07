import unittest
import numpy as np
try:
    import torch
except ImportError:
    torch=None
if torch is not None:
    from bracket_certificate import cert

@unittest.skipIf(torch is None,"optional CPU torch dependency")
class BracketCertificateTest(unittest.TestCase):
    def test_affine_bound_at_endpoints(self):
        self.assertTrue(cert(np.array([1.,1.,-1.,0.]),4096)["safe"])
        state=np.array([1.01,1.,-1.,0.])
        self.assertTrue(cert(state,32)["safe"])
        self.assertFalse(cert(state,128)["safe"])
        self.assertFalse(cert(np.array([1.,1.5,-1.,0.]),64)["safe"])
