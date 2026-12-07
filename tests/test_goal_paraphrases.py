import unittest
import numpy as np
from goal_paraphrases import TRAIN, DEV, TEST, HARD, extract, fit, metrics

class ParaphraseExperimentTest(unittest.TestCase):
    def test_disjoint_and_balanced_phrases(self):
        groups=[{q for _,_,q in extract(s)[0]} for s in (TRAIN,DEV,TEST,HARD)]
        self.assertEqual(sum(map(len,groups)),len(set.union(*groups)))
        for s in (TRAIN,DEV,TEST,HARD):
            self.assertEqual(len(set(np.bincount(extract(s)[2]))),1)

    def test_fit_scratch_deterministically_at_seed(self):
        a,_=fit(TRAIN,7,False)
        b,_=fit(TRAIN,7,False)
        self.assertTrue(all(np.array_equal(x,y) for x,y in zip(a,b,strict=True)))
        report=metrics(HARD,a)
        self.assertEqual(report["n"],6)
        self.assertEqual(report["contrast_total"],12)
