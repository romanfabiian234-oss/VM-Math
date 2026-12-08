import unittest

import torch

from learned_operation_triplets import OperationTriplets
from train_operand_support import support_loss


class OperandSupport(unittest.TestCase):
    def test_ambiguous_matches_are_ignored_not_treated_as_negatives(self):
        left=torch.zeros((1,2,8),dtype=torch.bool)
        right=torch.zeros_like(left)
        left[0,0,0]=left[0,0,1]=True
        right[0,0,2]=True
        logits=torch.zeros(1,4,requires_grad=True)
        support_loss(logits,torch.ones_like(logits,dtype=torch.bool),left,right).backward()
        self.assertEqual(logits.grad[0,:2].abs().sum().item(),0)
        self.assertLess(logits.grad[0,2].item(),0)
        self.assertGreater(logits.grad[0,3].item(),0)

    def test_zero_insertion_is_exact_and_positive_gain_can_influence_pairs(self):
        detached=OperationTriplets(64,True,True,support="detached")
        linked=OperationTriplets(64,True,True,support="linked")
        linked.load_state_dict(detached.state_dict())
        tok=torch.tensor([[4,3,2,7,8,9,11,12]])
        positions=torch.tensor([[1,3,6]])
        visible=torch.ones_like(positions,dtype=torch.bool)
        args=(tok,positions,visible,2)
        base=detached(*args,with_cube=True,with_support=True)
        change=linked(*args,with_cube=True,with_support=True)
        self.assertTrue(all(torch.equal(x,y) for x,y in zip(base,change,strict=True)))
        with torch.no_grad():
            linked.support_gain.fill_(.5)
        self.assertFalse(torch.equal(base[3],linked(*args,with_cube=True)[3]))
