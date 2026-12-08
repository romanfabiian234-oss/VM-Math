from math import gcd
import unittest

import numpy as np
import torch

from train_binary_gcd_policy import A_GT,B_GT,HALT,action,pack,pairs,teacher_trace


class BinaryGcdPolicyTest(unittest.TestCase):
    def test_six_actions_balanced_and_prefix_comparisons(self):
        x=pairs(np.random.default_rng(123),32,12)
        _,p,y=pack(x,32)
        self.assertEqual(torch.bincount(y,minlength=6).tolist(),[12]*6)
        self.assertEqual(p[:,-1].tolist(),(1+np.sign(x[:,0]-x[:,1])).tolist())
        self.assertEqual(action(171,173),B_GT)
        self.assertEqual(action(173,171),A_GT)

    def test_teacher_trace_has_terminal_state_and_independent_answer(self):
        for a,b in ((0,0),(3,6),(48,24),(2**39-1,2**39+1)):
            t=teacher_trace(a,b)
            self.assertEqual(t[-1][-1],HALT)
            factor=2**sum(h==1 for _,_,h in t)
            self.assertEqual(gcd(a,b),max(t[-1][:2])*factor)
