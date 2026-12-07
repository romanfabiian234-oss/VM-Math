import unittest
from fractions import Fraction

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from mathqa_program import BASE, allowed, features, flatten, program, score, words
from mathqa_verified import Approved, Rejected, compile_program, numbers


@unittest.skipIf(torch is None, "optional CPU torch dependency")
class ProgramDecoderTest(unittest.TestCase):
    def test_masks_numeric_values_and_keeps_source_order(self):
        self.assertEqual(words("Take 2,000 then 0.5%."), ["take", "@0", "then", "@1", "%"])
        a = Approved("take 4 and 5", "f", "", "add(n0,n1)", Fraction(9))
        b = Approved("take 7 and 8", "other", "", "multiply(n0,n1)", Fraction(56))
        self.assertTrue((features([a])[0] == features([b])[0]).all())

    def test_grammar_restricts_pointers_and_end(self):
        vocab = BASE + ("const_1",)
        self.assertEqual({vocab[i] for i in allowed(vocab, 1, 0, 1)}, {"n0", "const_1"})
        self.assertEqual({vocab[i] for i in allowed(vocab, 2, 1, 1)}, {"n0", "n1", "#0", "const_1"})
        self.assertNotIn(2, allowed(vocab, 3, 0, 0))
        self.assertEqual(allowed(vocab, 3, 14, 0), [2])

    def test_validity_and_answer_separate_from_program_match(self):
        q = "take 4 and 2"
        a = Approved(q, "", "", "divide(n0,n1)", Fraction(2))
        p = "subtract(n0,n1)"
        _, code = compile_program(p, numbers(q))
        self.assertEqual(program(flatten(code)), p)
        self.assertEqual(score([a, a, a], [p, "add(n0,n1)", "add(n0,#0)"]),
                         {"abstained": 1, "operation_sequence_exact": 0, "program_exact": 0,
                          "right": 1, "total": 3, "wrong": 1})
        with self.assertRaises(Rejected):
            program(["divide", "n0"])
