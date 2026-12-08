from fractions import Fraction
import unittest

from audit_blind_arithmetic import expression


class BlindReferenceTests(unittest.TestCase):
    def test_fraction_and_postorder(self):
        value,literals,ops=expression("(11-4)*3/2")
        self.assertEqual(value,Fraction(21,2))
        self.assertEqual(literals,[11,4,3,2])
        self.assertEqual(ops,[1,2,3])
        self.assertEqual(expression("0.1+0.2")[0],Fraction(3,10))

    def test_not_arbitrary_simulation_or_text(self):
        for x in ("2**10","7//2","1e3+1","(1,2)","2+foo","3<<4"):
            with self.subTest(x=x),self.assertRaises(ValueError):
                expression(x)

    def test_undefined_division_is_rejected(self):
        with self.assertRaises(ZeroDivisionError):
            expression("17/(4-4)")


if __name__=="__main__":
    unittest.main()
