import unittest
from fractions import Fraction as Q
from affine_text import solve


class AffineTextTest(unittest.TestCase):
    def test_unrecognized_effect_not_treated_as_one_address(self):
        start={'Ada':4,'Bea':9}
        got=solve(start,('Bea did something to her balance and also transferred coins.',),query='Ada')
        self.assertEqual(got.status,'unsupported')

    def test_nonquery_register_can_still_read_unknown_before_overwrite(self):
        start={'Ada':4,'Bea':9}
        moves=("Only Ada's balance changes; its new balance is unknown.",
               "Bea sets the balance equal to Ada's.","Ada now holds 7 credits.")
        self.assertEqual(solve(start,moves,query='Ada').minimum,Q(7))
        self.assertEqual(solve(start,moves,query='Bea').status,'range')
