import unittest
import numpy as np
try:
    import torch
except ImportError:
    torch=None
if torch is not None:
    from learned_bracket_state import panel,estimate,scores

@unittest.skipIf(torch is None,"optional CPU torch dependency")
class LearnedBracketTest(unittest.TestCase):
    def test_counter_and_negative_examples(self):
        s=panel(74,8,12,6,10)
        self.assertEqual(scores(s,estimate(s,[1,1,-1,0],True))["all_positions_exact"],8)
        x=panel(75,8,12,6,10,True)
        self.assertEqual(scores(x,estimate(x,[1,1,-1,0],False))["invalid_accepted"],0)

    def test_feedback_prevents_accumulated_bias(self):
        seq=np.array([[0]*20+[1]*20])
        w=[.96,.99,-.99,0.]
        self.assertGreater(scores(seq,estimate(seq,w,False))["max_depth_error"],
                           scores(seq,estimate(seq,w,True))["max_depth_error"])
