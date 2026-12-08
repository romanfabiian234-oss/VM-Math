"""Focused V61 diagnostics on synthetic twins only."""
import unittest

import torch

from neural_paired_final_goal_v61 import Model, paired_pointer_loss, validate_twins


class PairGoalTest(unittest.TestCase):
    def test_ranking_gradient_margin_zero_and_twin_invariance(self):
        x=torch.tensor([[1.,2.,9.],[4.,-2.,-8.]],requires_grad=True)
        y=torch.tensor([0,1]);m=torch.tensor([[True,True,False]]*2)
        score,receipt=paired_pointer_loss(x,y,m)
        rev,r=paired_pointer_loss(x.flip(0),y.flip(0),m.flip(0))
        self.assertTrue(torch.equal(score,rev));self.assertEqual(receipt,r)
        det,data=paired_pointer_loss(x,y,m,arm="detached")
        self.assertTrue(torch.equal(score,det));self.assertEqual(receipt,data)
        (gx,)=torch.autograd.grad(score,x,retain_graph=True)
        self.assertLess(gx[0,0],0);self.assertGreater(gx[0,1],0)
        self.assertGreater(gx[1,0],0);self.assertLess(gx[1,1],0)
        self.assertFalse(gx[:,2].any())
        (none,)=torch.autograd.grad(det,x,retain_graph=True);self.assertFalse(none.any())
        raw=x.square().sum()
        zero,_=paired_pointer_loss(x,y,m,weight=0.)
        self.assertTrue(torch.equal(raw,raw+zero))
        (a,)=torch.autograd.grad(raw,x,retain_graph=True)
        (b,)=torch.autograd.grad(raw+zero,x)
        self.assertTrue(torch.equal(a,b))

    def test_geometry_and_seed_identical_models(self):
        a=dict(prompt="Bo has 3 pencils and 5 markers. What about pencils?",
               prefix_value=9,final_number_index=0)
        b=dict(prompt="Bo has 3 pencils and 5 markers. What about markers?",
               prefix_value=9,final_number_index=1)
        self.assertEqual(validate_twins([a,b]),[(0,1)])
        with self.assertRaises(ValueError):
            validate_twins([a,{**b,"prefix_value":11}])
        torch.manual_seed(7);x=Model("active")
        torch.manual_seed(7);y=Model("detached")
        self.assertTrue(all(torch.equal(v,y.state_dict()[k]) for k,v in x.state_dict().items()))
