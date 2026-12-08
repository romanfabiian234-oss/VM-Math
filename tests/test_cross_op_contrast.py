import unittest

import torch

from audit_cross_op_rescue import interventions
from train_cross_op_contrast import alternatives,contrast


class CrossOpContrastTest(unittest.TestCase):
    def test_undefined_equivalent_and_preexisting_are_not_negatives(self):
        self.assertEqual(alternatives(2,2,0,{4,0}),[False,False,False,True])
        self.assertEqual(alternatives(3,0,0,{3}),[False,False,True,False])
        self.assertEqual(alternatives(3,2,1,{1}),[True,False,True,True])

    def test_known_op_and_fixed_pair_counterfactuals(self):
        logits=torch.tensor([3.,2.,0.,0.,-1.])
        scores=torch.zeros((4,3,3))
        scores[0,0,0]=8.
        scores[1,2,1]=9.
        self.assertEqual(interventions(logits,scores,1,(2,),(1,)),(True,True))
        self.assertEqual(interventions(logits,scores,1,(1,),(2,)),(False,False))

    def test_gradients_flow_only_into_certified_competitors(self):
        gold=torch.tensor([1])
        left=torch.tensor([[True,False]])
        right=torch.tensor([[False,True]])
        logits=torch.tensor([[2.,1.,0.,0.,3.]],requires_grad=True)
        scores=torch.tensor([[[[1.,0.],[0.,0.]]]*4],requires_grad=True)
        delta=contrast(logits,scores,gold,left,right,torch.tensor([[True,True,False,False]]))
        delta.backward()
        self.assertGreater(float(logits.grad[0,0]),0.)
        self.assertLess(float(logits.grad[0,1]),0.)
        self.assertTrue(torch.equal(logits.grad[0,2:],torch.zeros(3)))
        self.assertEqual(float(contrast(logits,scores,gold,left,right,torch.zeros((1,4),dtype=torch.bool))),0.)

    def test_commutation_and_score_offset(self):
        mask=torch.tensor([[True,False]])
        logits=torch.tensor([[1.,2.,3.,4.,5.]])
        cube=torch.arange(16,dtype=torch.float32).reshape(1,4,2,2)
        offsets=torch.tensor([2.,-1.,15.,4.])[None,:,None,None]
        args=(logits,cube,torch.tensor([0]),mask,~mask,torch.tensor([[False,True,True,False]]))
        rev=(logits,cube+offsets,args[2],~mask,mask,args[-1])
        self.assertTrue(torch.allclose(contrast(*args),contrast(*rev)))
