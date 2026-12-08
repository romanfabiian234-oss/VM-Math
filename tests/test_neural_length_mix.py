import unittest
import numpy as np

from neural_length_mix import buckets,sample_short


class LengthMixTests(unittest.TestCase):
    def test_seed_and_original_training_coverage(self):
        rows=[([],[],[None]*len_) for len_ in (1,2,2,3,4,5,8)]
        ix=buckets(rows)
        self.assertEqual([len(i) for i in ix],[1,2,1,1,2])
        a=sample_short(np.random.default_rng(11),ix,5000)
        b=sample_short(np.random.default_rng(11),ix,5000)
        self.assertTrue(np.array_equal(a,b))
        self.assertGreater(np.isin(a,[1,2]).sum(),1500)
        self.assertLess(np.isin(a,[1,2]).sum(),2350)
        self.assertTrue(np.all(a>=0) and np.all(a<len(rows)))
