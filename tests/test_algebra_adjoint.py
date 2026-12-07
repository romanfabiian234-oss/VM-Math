import unittest
from fractions import Fraction as Q
from algebra_adjoint import adjoint


class AdjointProof(unittest.TestCase):
    def test_recover_original_weights_with_scaled_duplicate(self):
        mat=[({0:2,1:3},4),({0:Q(1,2),1:Q(3,4)},1),({1:1},2)]
        q={0:1}
        self.assertEqual(adjoint(2,mat,q).claim.answer,Q(-1))

    def test_recover_contradiction_after_pivots(self):
        mat=[({0:1,1:1},3),({1:1},2),({0:2},6)]
        self.assertEqual(adjoint(2,mat,{0:1}).claim.status,"inconsistent")
