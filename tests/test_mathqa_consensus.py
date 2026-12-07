from fractions import Fraction as Q
import unittest
try:
    import torch
except ImportError:
    torch=None
if torch is not None:
    from mathqa_consensus import execute,gates

@unittest.skipIf(torch is None,"optional CPU torch dependency")
class ConsensusTest(unittest.TestCase):
    def test_numeric_agreement_need_not_prove_same_reasoning(self):
        v=execute("add(n0,n1)",[Q(2),Q(2)])
        w=execute("multiply(n0,n1)",[Q(2),Q(2)])
        self.assertEqual(gates(v,w)["agree_value"],4)
        self.assertIsNone(gates(v,w)["agree_program"])

    def test_reject_invalid_non_matching_and_accept_zero(self):
        v=execute("subtract(n0,n1)",[Q(2),Q(2)])
        self.assertIsNone(gates(v,None)["agree_value"])
        self.assertEqual(gates(v,v)["agree_program"],0)
        self.assertIsNone(execute("divide(n0,n1)",[Q(2),Q(0)]))
