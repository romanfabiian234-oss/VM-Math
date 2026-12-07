from fractions import Fraction as Q
import unittest
from polynomial_hybrid import solve,verify_certificate,Unsupported

class HybridPolynomialTest(unittest.TestCase):
    def test_factor_keeps_scale_and_multiplicity(self):
        scale,roots,var,used,_=solve("Factor 2*(x - 3)**2.",True)
        self.assertEqual((scale,roots,var,used),(Q(2),((Q(3),2),),"x",False))

    def test_large_roots_trigger_verified_fallback(self):
        q="Solve (x - 3000001)*(x + 3000007) = 0."
        with self.assertRaisesRegex(Unsupported,"factor_search_budget"):
            solve(q,False)
        _,roots,_,used,_=solve(q,True)
        self.assertTrue(used)
        self.assertEqual(roots,((Q(-3000007),1),(Q(3000001),1)))

    def test_reject_wrong_and_incomplete_certificate(self):
        poly=[Q(-1),Q(0),Q(1)]
        for bad in ([(Q(1),1)],[(Q(1),2)],[(Q(2),True)]):
            with self.assertRaises(Unsupported):
                verify_certificate(poly,Q(1),bad)
