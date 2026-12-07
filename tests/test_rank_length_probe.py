import unittest
import numpy as np
from rank_length_probe import project,score

class RankLengthProbeTest(unittest.TestCase):
    def test_learned_bias_can_break_rightmost_rule_but_tying_fixes_it(self):
        w=np.array([2.70,2.74,-2.8,-2.79,5.5,0,0],np.float32)
        row=((1,.3),(0,.301))
        self.assertGreater(score(w,row)[0],score(w,row)[1])
        self.assertLess(score(project(w),row)[0],score(project(w),row)[1])
        with self.assertRaises(ValueError):project(np.array([2.7,-2.7,2.8,-2.8,5.5,0,0]))
