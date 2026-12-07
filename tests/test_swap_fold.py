import unittest
from fractions import Fraction as Q
from swap_fold import fold
from swap_probability import distribution


class OptionalSwapFoldTest(unittest.TestCase):
    def test_identical_edges_merge_across_disjoint_swaps(self):
        e=((0,1,Q(1,2)),(2,3,Q(1,3)),(1,0,Q(2,5)),(3,2,Q(1,3)))
        result=fold(e,4)
        self.assertEqual(result,((0,1,Q(1,2)),(2,3,Q(4,9))))
        self.assertEqual(distribution(4,e,(0,2)).masses,distribution(4,result,(0,2)).masses)

    def test_touching_edge_must_not_be_skipped(self):
        e=((0,1,Q(1)),(1,2,Q(1)),(0,1,Q(1)))
        self.assertEqual(fold(e,3),e)

    def test_lazy_product_after_integer_bound(self):
        from swap_fold import fold_product
        w=((0,1,Q(1,43)),(1,0,Q(2,11)),(0,1,Q(1,2)),(0,1,Q(1)))
        self.assertEqual(fold_product(w,2),fold(w,2))
        self.assertIsNone(fold_product(((0,1,Q(1,43)),)*30,2,bit_cap=32))
