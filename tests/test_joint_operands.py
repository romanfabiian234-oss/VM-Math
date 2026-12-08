import unittest

import numpy as np
import torch

from train_constant_planner import batch
from learned_joint_operands import JointFactor,joint_loss


class JointOperandTests(unittest.TestCase):
    def test_joint_projection_keeps_selected_pair_and_masks_hidden_slots(self):
        model=JointFactor(16).eval()
        q,p,m,o,l,r=batch([([2,6,7],[1,2],[(1,(0,),(1,))])],np.arange(1))
        op,left,right,j=model(q,p,m,2,with_joint=True)
        n=j.shape[-1]
        best=j.flatten(-2).argmax(-1)
        self.assertTrue(torch.equal(best//n,left.argmax(-1)))
        self.assertTrue(torch.equal(best%n,right.argmax(-1)))
        self.assertTrue(torch.equal(j[...,2,:],torch.full_like(j[...,2,:],-1e4)))
        loss=joint_loss(op,j,o,l,r)
        loss.backward()
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertGreater(float(model.right_link.weight.grad.abs().sum()),0)

    def test_commutation_valid_for_addition_but_not_subtraction(self):
        left=torch.tensor([[[True,False]]])
        right=~left
        op=torch.zeros((1,1,5))
        j=torch.tensor([[[[0.,1.],[9.,0.]]]])
        add,sub=torch.tensor([[0]]),torch.tensor([[1]])
        self.assertLess(float(joint_loss(op,j,add,left,right,True)),
                        float(joint_loss(op,j,add,left,right)))
        self.assertEqual(float(joint_loss(op,j,sub,left,right,True)),
                         float(joint_loss(op,j,sub,left,right)))


if __name__=="__main__":
    unittest.main()
