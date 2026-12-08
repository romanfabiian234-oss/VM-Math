import unittest
import torch

from neural_sibling_goal_contrast import first_score,pair_likelihood


class GoalContrastTest(unittest.TestCase):
    def test_pair_score_rewards_correct_goal_without_changing_numeric_data(self):
        op=torch.zeros(2,5)
        cube=torch.zeros(2,4,4,4)
        g=torch.tensor([2,2])
        l=torch.tensor([[1,0,0,0],[0,0,1,0]],dtype=torch.bool)
        r=torch.tensor([[0,1,0,0],[0,0,0,1]],dtype=torch.bool)
        old=pair_likelihood(op,cube,(g,l,r),(g,l.roll(1,0),r.roll(1,0)))
        cube[0,2,0,1]=3.
        cube[1,2,3,2]=3.
        new=pair_likelihood(op,cube,(g,l,r),(g,l.roll(1,0),r.roll(1,0)))
        self.assertLess(float(new),float(old))

    def test_refuses_stop_invisible_and_unmatched_twins(self):
        op=torch.zeros(2,5)
        cube=torch.zeros(2,4,3,3)
        l=torch.tensor([[1,0,0],[0,1,0]],dtype=torch.bool)
        r=l.roll(1,0)
        with self.assertRaisesRegex(ValueError,"STOP"):
            first_score(op,cube,torch.tensor([2,4]),l,r)
        with self.assertRaisesRegex(ValueError,"pairing"):
            pair_likelihood(op,cube,(torch.tensor([0,1]),l,r),(torch.tensor([0,1]),l,r))
        with self.assertRaisesRegex(ValueError,"outside"):
            first_score(op,cube-10000,torch.tensor([2,2]),l,r)
