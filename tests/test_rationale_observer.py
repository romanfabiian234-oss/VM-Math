import unittest
from unittest.mock import patch

import numpy as np
import torch

from learned_operation_triplets import OperationTriplets
from learned_rationale_observer import RationaleObserver,observer_loss,preceding_good
from train_constant_planner import batch


class RationaleObserverTests(unittest.TestCase):
    def test_strict_shift_allows_current_failure_then_masks_later(self):
        op=torch.tensor([[2,1,0,4],[2,1,0,4],[2,1,4,-100]])
        left=torch.zeros((3,4,5),dtype=torch.bool)
        right=left.clone()
        left[:,:,1]=True;right[:,:,2]=True
        def as_logits(v):
            return torch.nn.functional.one_hot(torch.tensor(v),5).float()
        actual=(as_logits([[2,3,0,4],[2,1,0,4],[2,1,1,4]]),
                as_logits([[1,1,1,1],[2,1,1,1],[1,1,1,1]]),
                as_logits([[2,2,2,2],[1,2,2,2],[2,2,2,2]]))
        self.assertEqual(preceding_good(actual,(op,left,right)).tolist(),
                         [[True,True,False,False],[True,False,False,False],[True,True,False,False]])

    def test_detaches_targets_always_and_control_hidden_only(self):
        model=RationaleObserver(4)
        state=torch.randn(2,3,4,requires_grad=True)
        target=torch.randn(2,2,4,requires_grad=True)
        is_match=torch.tensor([[True,False,False],[True,True,False]])
        rows=torch.tensor([0,1]);steps=torch.tensor([1,1]);order=torch.tensor([0,1])
        loss,n=observer_loss(model,state,is_match,(rows,steps,order),target,linked=False)
        self.assertEqual(n,1);loss.backward()
        self.assertIsNone(state.grad);self.assertIsNone(target.grad)
        loss,n=observer_loss(model,state,is_match,(rows,steps,order),target,linked=True)
        loss.backward()
        self.assertGreater(float(state.grad.abs().sum()),0.)
        self.assertIsNone(target.grad)

    def test_observer_cannot_change_unforced_inference(self):
        q,p,m,o,l,r=batch([([2,6,7],[1,2],[(0,(0,),(1,))])],np.arange(1))
        b=OperationTriplets(30,True,True).eval()
        x=OperationTriplets(30,True,True,rationale_head=True).eval()
        x.load_state_dict(b.state_dict(),strict=False)
        with patch.object(x.rationale_head,"forward",side_effect=AssertionError("unexpected observer at inference")):
            a=x(q,p,m,o.shape[1],with_cube=False)
            c=b(q,p,m,o.shape[1],with_cube=False)
            self.assertTrue(all(torch.equal(i,j) for i,j in zip(a,c,strict=True)))
        out=x(q,p,m,o.shape[1],with_action_states=True)
        self.assertEqual(out[-1].shape,(1,o.shape[1],96))
        context=x.planner_context(q,p,m)
        self.assertTrue(torch.equal(x.initial(context[0]),out[-1][:,0]))


if __name__=="__main__":
    unittest.main()
