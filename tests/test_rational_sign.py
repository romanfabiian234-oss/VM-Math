import unittest
from dataclasses import replace
from rational_sign import inequality,verify_certificate


class RealInequalities(unittest.TestCase):
    def test_removed_factor_still_pole(self):
        f=(1,-2,1);g=(-1,1)
        z=inequality(f,g,">=")
        self.assertEqual(z.intervals,(False,True))
        self.assertEqual(z.selected_roots,(False,))
        self.assertEqual(z.roots[0].kind,"pole")
        self.assertTrue(verify_certificate(f,g,">=",z))

    def test_repeat_root_no_sign_change(self):
        z=inequality((1,-2,1),(1,),"<=")
        self.assertEqual(z.intervals,(False,False))
        self.assertEqual(z.selected_roots,(True,))
        self.assertFalse(verify_certificate((1,-2,1),(1,),"<=",replace(z,roots=())))

    def test_zero_numerator_only_domain_holes(self):
        z=inequality((0,),(-1,0,1),"==")
        self.assertEqual(z.intervals,(True,True,True))
        self.assertEqual(z.selected_roots,(False,False))

    def test_resource_bound_not_a_result(self):
        self.assertEqual(inequality((-1,0,1),(1,),">",cap=1).status,"resource_bound")

    def test_exact_homogeneous_sign_for_negative_fraction(self):
        from rational_sign import homogeneous_sign,value,sign
        from fractions import Fraction as Q
        p=(3,-4,0,2,1)
        for x in (Q(-7,13),Q(0),Q(3,5),Q(1,2**61)):
            self.assertEqual(homogeneous_sign(p,x),sign(value(p,x)))

    def test_parity_sweep_flags_poles_when_the_sign_does_not_flip(self):
        from sturm_parity import parity_classify
        from rational_sign import classify,isolate,squarefree,multiply
        a=(-1,1);p=multiply(multiply(a,a),a);q=a
        b,_=isolate(squarefree(multiply(p,q)))
        self.assertEqual(parity_classify(p,q,">=",b),classify(p,q,">=",b))
        self.assertEqual(parity_classify(p,q,">=",b)[1],(True,True))
