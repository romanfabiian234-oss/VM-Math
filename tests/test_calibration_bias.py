import unittest
from fractions import Fraction as Q
from sensor_calibration import bayes,examples
from calibration_bias import law,model,posterior


class CalibrationBiasTest(unittest.TestCase):
    def test_balanced_model_agrees_with_exact_binomial_likelihood(self):
        x=model(((.5,.5),),(2/3,))
        for pairs,_ in examples(973181,28,18,Q(2,3)):
            self.assertAlmostEqual(posterior(pairs,x),float(bayes(pairs,Q(2,3))),places=12)

    def test_probabilities_normalized_even_when_sign_is_negative(self):
        for a,b in ((.8,.2),(.1,.9),(.5,.5)):
            for s in (-1,1):
                self.assertAlmostEqual(sum(law(a,b,.73,s)),1.)
