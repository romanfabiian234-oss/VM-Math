import unittest
from expression_eval import Unsupported
from learned_rational_input import compile_side
from vm_math_affine_neural_expression import parser_for


class LearnedRationalInputTest(unittest.TestCase):
    def test_large_literal_and_associative_order(self):
        g,p=compile_side("65535 - x - 4",parser_for())
        self.assertEqual(g[-1],((1,0,1),(1,3,2)))
        self.assertEqual(g[0].tolist(),[0,1,0])
        self.assertTrue(g[2][0].all())
        self.assertEqual(p[-1],("binary","-"))
        with self.assertRaisesRegex(Unsupported,"literal_bound"):
            compile_side("65536+x",parser_for())
