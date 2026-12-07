import unittest
from typed_stack import independent,explicit,scalar

class TypedStackTest(unittest.TestCase):
    def test_parallel_counts_do_not_prove_nesting(self):
        seq=[1,2,-1,-2]
        self.assertTrue(independent(seq))
        self.assertFalse(explicit(seq))
        self.assertFalse(scalar(seq))

    def test_scalar_known_precision_boundary(self):
        self.assertTrue(scalar([3]*26+[-3]*26))
        self.assertFalse(scalar([3]*27+[-3]*27))
