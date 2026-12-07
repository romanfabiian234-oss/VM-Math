import unittest
from itertools import product
from pathlib import Path

import numpy as np

from learned_slice import panels,predict,reference,rollout,table,truth
from slice_certificate import continuous_band,modes
from slice_contraction import smooth


class LearnedSliceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(Path('checkpoints/learned-slice.npz'),allow_pickle=False) as data:
            cls.weights=tuple(data[f's7_full_{i}'] for i in range(4))

    def test_exact_table_and_new_width(self):
        legal=table()
        y=np.array([truth(*map(bool,p)) for p in legal])
        self.assertTrue(np.array_equal(predict(legal,self.weights)>=.5,y))
        for n,w,q in panels(72141,19,43,15,'mixed'):
            self.assertEqual(rollout(self.weights,n,w,q,project=True),reference(n,w,q))

    def test_compact_band_positive_only_after_contraction(self):
        for _,weights in modes(self.weights):
            self.assertLess(continuous_band(weights,.05),0)
            self.assertGreater(continuous_band(weights,.05,smooth),.02)

    def test_actual_raw_corner_can_leave_small_band(self):
        for r in table():
            ref=truth(*map(bool,r))
            for i,j in product((0,1),repeat=2):
                if r[2] and i!=j:
                    continue
                source=r[:]
                for idx,k in enumerate((i,j)):
                    source[idx]=(1-.05+.05*k) if r[idx] else .05*k
                got=float(predict(source,self.weights))
                if (got<.95 if ref else got>.05):
                    return
        self.fail('bounded continuous state did not reveal a regression')
