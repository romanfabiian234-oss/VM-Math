from fractions import Fraction
import unittest

import torch

from train_rational_goal_proposal import OPS,TAIL,Proposal,oracle,pack,target_map


class RationalGoalProposalTest(unittest.TestCase):
    def test_labels_enumerate_valid_two_step_paths_but_not_trivial_goals(self):
        v=(Fraction(2,5),Fraction(-3,7),Fraction(11,9))
        d=target_map(v); direct=set(v)|{oracle(v,p) for p in OPS}|{Fraction(0)}
        self.assertTrue(d)
        self.assertFalse(any(x in direct for x in d))
        for target,firsts in d.items():
            for i in firsts:
                sub=v+(oracle(v,OPS[i]),)
                self.assertTrue(any(oracle(sub,t)==target for t in TAIL))

    def test_no_goal_route_does_not_see_goal_bits(self):
        v=(Fraction(2,5),Fraction(-3,7),Fraction(11,9))
        x,y=pack([(v,Fraction(1,101),(0,)),(v,Fraction(17,7),(0,))])
        net=Proposal("no_target").eval();z=net(x)
        self.assertTrue(torch.equal(z[0],z[1]))
