import unittest
import numpy as np
import torch

from audit_lexical_quantity_edges import features
from learned_operation_triplets import OperationTriplets
from learned_trace_planner import MENTIONS
from train_lexical_quantity_edges import EdgeAdapter,edges


class LexicalEdgeTests(unittest.TestCase):
    def test_no_clear_question_is_zero_and_rotation_preserves_marginals(self):
        a="The violet boxes held 17 badges and the silver bin had 5 coins."
        self.assertFalse(np.any(edges(a,"aligned")))
        body="In the violet box lie 17 stamps and 5 badges, while the silver bin holds 9 coins and 6 rings."
        q=body+" How many stamps and badges lie in the violet box?"
        e,text=features(q)
        self.assertTrue(text.endswith(" "))
        self.assertGreater(e[0],e[-1])
        aligned,rotated=(edges(q,k) for k in ("aligned","rotated"))
        self.assertEqual(sorted(map(tuple,aligned)),sorted(map(tuple,rotated)))
        self.assertFalse(np.array_equal(aligned,rotated))

    def test_zero_head_is_bit_exact_in_full_free_decode(self):
        torch.manual_seed(91)
        net=OperationTriplets(40,True,True).eval()
        x=torch.tensor([[2,6,7,8,0],[2,8,5,7,9]])
        p=torch.zeros((2,MENTIONS),dtype=torch.long)
        p[:,:4]=torch.tensor([1,2,3,4])
        m=torch.zeros_like(p,dtype=torch.bool);m[:,:4]=True
        adapter=EdgeAdapter(net).eval()
        op0=net(x,p,m,4,with_cube=True)
        op1=adapter(x,p,m,4,torch.rand((2,MENTIONS,2)),with_cube=True)
        self.assertTrue(all(torch.equal(x,y) for x,y in zip(op0,op1,strict=True)))
        self.assertEqual(sum(p.numel() for p in adapter.parameters() if p.requires_grad),4)
