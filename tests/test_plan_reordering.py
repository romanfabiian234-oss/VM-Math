import unittest
import torch

from learned_plan_reordering import alternative,combined_loss
from train_constant_planner import CORE


class PlanReorderingTests(unittest.TestCase):
    def test_valid_order_remaps_results_and_keeps_division_direction(self):
        a=[(0,(0,),(1,)),(2,(2,),(3,)),(3,(CORE,),(CORE+1,))]
        b=alternative(a)
        self.assertEqual(b,((2,(2,),(3,)),(0,(0,),(1,)),(3,(CORE+1,),(CORE,))))

    def test_refuses_ambiguous_intermediate_dead_step_and_flat_chain(self):
        self.assertIsNone(alternative([(0,(0,),(1,)),(2,(2,),(3,)),(3,(CORE,0),(CORE+1,))]))
        self.assertIsNone(alternative([(0,(0,),(1,)),(2,(2,),(3,)),(3,(CORE,),(1,))]))
        self.assertIsNone(alternative([(0,(0,),(1,)),(2,(CORE,),(2,)),(3,(CORE+1,),(3,))]))

    def test_equal_references_and_absent_alternative_preserve_control(self):
        op=torch.randn(2,3,5,requires_grad=True)
        cube=torch.randn(2,3,4,6,6,requires_grad=True)
        chosen=torch.tensor([[2,1,4],[1,4,-100]])
        left=torch.zeros((2,3,6),dtype=torch.bool)
        right=left.clone()
        left[:,:,0]=True;right[:,:,1]=True
        y=(chosen,left,right)
        got=combined_loss(op,cube,y,y,torch.tensor([True,False]),mixture=True)
        want=combined_loss(op,cube,y,y,torch.tensor([True,False]),mixture=False)
        self.assertTrue(torch.allclose(got,want))
        got.backward()
        self.assertTrue(torch.isfinite(cube.grad).all())
