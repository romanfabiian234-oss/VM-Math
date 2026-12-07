from fractions import Fraction as Q
import unittest
import numpy as np
try:
    import torch
except ImportError:
    torch=None
if torch is not None:
    from mathqa_rerank import feat,valid

@unittest.skipIf(torch is None,"optional CPU torch dependency")
class ProgramRerankTest(unittest.TestCase):
    def test_features_mask_numbers_and_use_operation(self):
        a=valid("add(n0,n1)",[Q(3),Q(4)])
        b=valid("multiply(n0,n1)",[Q(7),Q(9)])
        self.assertTrue(np.array_equal(feat("take 3 and 4",a[1]),feat("take 7 and 9",a[1])))
        self.assertFalse(np.array_equal(feat("take 3 and 4",a[1]),feat("take 7 and 9",b[1])))
        self.assertIsNone(valid("divide(n0,#0)",[Q(1),Q(2)]))
