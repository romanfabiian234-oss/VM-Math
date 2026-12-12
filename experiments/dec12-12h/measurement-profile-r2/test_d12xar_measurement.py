"""Portable tests for measured proportional transfer; no corpus or model."""
from fractions import Fraction
from itertools import product
import unittest
from d12xsr_quantity_intent import ratio,Intent
from d12xar_measurement import contract,stages,transformed,audit,verify

class Measurement(unittest.TestCase):
    def test_checked_grid(self):
        self.assertEqual(verify(),dict(cases=20250,loss=2970,gain=1527,both=720,reject=7))

    def test_an_integer_per_liter_can_disappear(self):
        # An authored fixture: six kg of product for three liters.
        # Scaling both volume figures leaves the 10 kg target fixed.
        x=(6,5,3);y=transformed(x,1000)
        self.assertEqual(stages(x)[1],10)
        self.assertIsNone(stages(y)[1])
        self.assertEqual(contract(x),contract(y))
        self.assertEqual(stages(y)[0],10)

    def test_inverse_rate_can_appear(self):
        x=(6,2,3);y=transformed(x,1000)
        self.assertIsNone(stages(x)[4])
        self.assertEqual(stages(y)[4],4)
        self.assertEqual(contract(x),contract(y))

    def test_noninteger_quantity_is_not_a_count(self):
        # No 3-slot strict integer representative on this input.
        v=contract((5,3,2))
        self.assertEqual(v,Fraction(15,2))
        self.assertEqual(stages((5,3,2)),(None,)*5)
        self.assertEqual(ratio(15,2,Intent.MAX_WHOLE).value,7)
        self.assertEqual(ratio(15,2,Intent.REQUIRED_WHOLE).value,8)
        self.assertEqual(ratio(15,2,Intent.UNKNOWN).status,'abstain')

    def test_whole_prerequisite_not_repaired(self):
        # Five objects assigned equally between two bins cannot define a
        # whole-object rate. Multiplying a fractional rate by six does not
        # certify that this intermediate assignment was physically possible.
        self.assertIsNone(stages((5,6,2))[1])
        self.assertEqual(stages((5,6,2))[0],15)

    def test_only_product_first_has_the_widest_integer_domain(self):
        # Extensional inclusion is algebraic; finite witnesses disprove
        # equality with each of the four more restrictive alternatives.
        x=(4,9,6)
        self.assertEqual(stages(x),(6,None,None,None,None))
        for x in product(range(1,9),repeat=3):
            value=contract(x);outputs=stages(x)
            self.assertEqual(outputs[0]is not None,value.denominator==1)
            self.assertTrue(all(z is None or z==value for z in outputs))

    def test_normalized_output_units_are_a_separate_axis(self):
        # Change output and input units independently (positive factors).
        for a,b,c,k,m in product(range(1,7),range(1,7),range(1,7),(1,3,10),(1,2,5)):
            u=(m*a,k*b,k*c);val=contract(u);div=(m*a*b)%c==0
            self.assertEqual(val,m*contract((a,b,c)))
            self.assertEqual(tuple(z is not None for z in stages(u)),
                (div,(m*a)%(k*c)==0,b%c==0,div and c%b==0,div and (k*c)%(m*a)==0))

if __name__=='__main__':unittest.main()
