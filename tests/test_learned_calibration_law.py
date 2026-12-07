import unittest
import numpy as np
from fractions import Fraction as Q
from learned_calibration_law import GRID,likelihood,apply
from sensor_calibration import bayes


class LearnedCalibrationLawTest(unittest.TestCase):
    def test_analytic_log_likelihood_reduces_to_single_strength(self):
        w=np.full(len(GRID),-1000.)
        w[1]=0.
        pairs=((1,1),(-1,-1),(1,1),(1,-1))
        # Other mixture weights must be near but not exactly zero in the log domain.
        w[w<-40]=-40
        self.assertAlmostEqual(float(apply(pairs,w)),float(bayes(pairs,Q(2,5))),places=12)

    def test_sign_orientation_is_symmetric(self):
        x=((1,1),(1,1),(1,-1),(-1,1))
        self.assertTrue(np.allclose(likelihood(x),likelihood(tuple((a,-b) for a,b in x))))
