import unittest
from fractions import Fraction as Q
from noisy_probability import inferred
from sensor_dependence import independent_marginals,joint_likelihood
from sensor_dependence_probe import direct,panels


class SensorDependenceTest(unittest.TestCase):
    def test_independent_forward_worlds(self):
        for k in ('duplicate','impossible','independent','mixed'):
            for e,y,h,g in panels(618397,k,28):
                got=inferred(e,joint_likelihood(y,h,g))
                self.assertEqual((got.evidence,got.mean,got.variance),direct(e,y,h,g))

    def test_duplicate_not_double_evidence(self):
        p={-1:Q(1,4),0:Q(3,4)}
        g=({0:Q(1)},)*2
        self.assertEqual(joint_likelihood((1,1),p,g),{1:Q(3,4),2:Q(1,4)})
        self.assertEqual(independent_marginals((1,1),p,g),{1:Q(9,16),2:Q(1,16)})
