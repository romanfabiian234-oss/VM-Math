import unittest
import numpy as np
import torch

from learned_infix_binding import Binder,lex_side


class InfixBindingTest(unittest.TestCase):
    def test_lexing_masks_numeric_magnitude_but_preserves_the_typed_locations(self):
        a,i,m=lex_side("(-15)*x + 3")
        b,j,n=lex_side("(-513)*x + 7000")
        np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(i,j)
        self.assertEqual((m,n),([15,3],[513,7000]))
        self.assertEqual(tuple(Binder()(torch.tensor(a[None]),torch.tensor(i[None]),4).shape),(1,2,4))
