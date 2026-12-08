import unittest
from neural_local_quantity_span import neighbors


class LocalQuantitySpanTest(unittest.TestCase):
    def test_same_quantity_context_after_fact_permutation(self):
        a="baker packs 7 muffins . shop stocks 8 chairs .".split()
        b="shop stocks 8 chairs . baker packs 7 muffins .".split()
        u,v=neighbors(a,[2,7]),neighbors(b,[2,7])
        self.assertEqual([a[i] for i in u[2]],[b[i] for i in v[7]])
        self.assertEqual([a[i] for i in u[7]],[b[i] for i in v[2]])
        self.assertNotEqual([a[i] for i in u[2]],[a[i] for i in u[7]])

    def test_decimal_fragment_not_a_sentence_boundary(self):
        a="shop charges 3 . 5 dollars each . later .".split()
        self.assertIn(a.index("dollars"),neighbors(a,[2])[2])
        self.assertNotIn(a.index("later"),neighbors(a,[2])[2])
