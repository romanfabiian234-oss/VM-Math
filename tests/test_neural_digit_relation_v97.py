"""Synthetic graph checks, no fitting or finite-state claims."""
import unittest

import torch

from neural_digit_relation_v97 import EQUAL,Model


class DigitRelationTest(unittest.TestCase):
    def test_soft_graph_and_lengths(self):
        torch.manual_seed(37);m=Model()
        a=torch.tensor([[0,0,4],[0,9,9]])
        b=torch.tensor([[3,0,2],[0,9,8]])
        o=m(a,b,torch.tensor([1,2]))
        self.assertEqual(o["prefix_logits"].shape,(2,3,3))
        self.assertEqual(o["valid_mask"].tolist(),[[False,False,True],[False,True,True]])
        self.assertTrue(o["state_probs"][0,:2,EQUAL].eq(1).all())
        m(a,b)["logits"].square().sum().backward()
        self.assertGreater(m.digit.weight.grad.abs().sum(),0)
        state=torch.tensor([[.2,.6,.2]],requires_grad=True)
        m.transition(state,torch.tensor([4]),torch.tensor([9])).square().sum().backward()
        self.assertGreater(state.grad.abs().sum(),0)

    def test_hard_matches_literal_argmax_feedback_and_validates(self):
        m=Model();a=torch.tensor([[2,2,1,4]]);b=torch.tensor([[2,7,8,1]])
        v=m(a,b,hard=True);again=m(a,b,hard=True)
        self.assertTrue(torch.equal(v["state_probs"],again["state_probs"]))
        p=torch.tensor([[0.,1.,0.]])
        for i in range(a.shape[-1]):
            z=m.transition(p,a[:,i],b[:,i])
            p=torch.nn.functional.one_hot(z.argmax(-1),3).float()
            self.assertTrue(torch.equal(z,v["prefix_logits"][:,i]))
            self.assertTrue(torch.equal(p,v["state_probs"][:,i]))
        with self.assertRaises(ValueError):m(torch.tensor([[-1]]),torch.tensor([[1]]))
        with self.assertRaises(ValueError):m(a,b,torch.tensor([0]))
        with self.assertRaises(ValueError):m.transition(torch.tensor([[1.,1.,1.]]),a[:,0],b[:,0])
