import unittest
import numpy as np
try:
    import torch
except ImportError:
    torch=None
if torch is not None:
    from certified_learned_syntax import rank_certificate,build
    from expression_eval import parse,Unsupported

@unittest.skipIf(torch is None,"optional CPU torch dependency")
class CertifiedSyntaxTest(unittest.TestCase):
    def test_sufficient_rank_margin(self):
        w=np.array([5.,5.,0.,0.,2.,0.,0.],dtype=np.float32)
        self.assertTrue(rank_certificate(w,110)["safe"])
        self.assertFalse(rank_certificate(w*np.array([1.,.7,1.,1.,1.,1.,1.]),110)["safe"])
        self.assertEqual(build("3*(2+4)-5+2",w,[1,1,-1,0]),parse("3*(2+4)-5+2"))
        with self.assertRaises(Unsupported):build("4+(2*3",w,[1,1,-1,0])
