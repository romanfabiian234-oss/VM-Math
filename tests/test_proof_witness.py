import unittest
import numpy as np
from proof_witness import replay,select


class LearnedProofWitnessTest(unittest.TestCase):
    def test_false_rule_proposals_never_enter_proof(self):
        w=(np.zeros((3,10),np.float32),np.zeros(10,np.float32),
           np.zeros(10,np.float32),np.array(10.,np.float32))
        rule=((0,1,2),(2,None,3),(0,None,4))
        self.assertEqual(select(w,5,{0},rule,{3}).status,'unresolved')
        result=select(w,5,{0,1},rule,{3})
        self.assertEqual(result.status,'proved')
        self.assertTrue(replay({0,1},rule,{3},result.ordered_rule_indices))
        self.assertEqual(len(result.ordered_rule_indices),2)

    def test_proposed_trace_respects_order(self):
        r=((0,None,1),(1,None,2))
        self.assertFalse(replay({0},r,{2},(1,0)))
