"""Focused raw and direct binding tests; no corpus/model fitting."""
import unittest

import torch
from torch.nn import functional as F

from neural_query_bound_event_roles_v76 import Model,collate,goal_role_loss,goal_role_targets
from neural_event_decision_roles_v73 import Model as V73


class GoalBindingTest(unittest.TestCase):
    def test_role_swap_and_padding(self):
        m=Model()
        a=torch.tensor([[[1.,0.,0.],[0.,0.,1.],[0.,1.,0.]]])
        mask=torch.tensor([[True,True,False]])
        g=torch.tensor([[1.,0.,0.]])
        h=torch.tensor([[0.,0.,1.]])
        with torch.no_grad():
            m.role_binding.weight.fill_(1.)
        self.assertEqual(m.binding_correction(a,g,mask).tolist(),[[1.,0.,0.]])
        self.assertEqual(m.binding_correction(a,h,mask).tolist(),[[0.,1.,0.]])

    def test_identical_init_exact_parity_and_real_gradient(self):
        raw=dict(prompt="Ana accepted 4 apples and planned 8 hats. Which requirement was planned?",
                 prefix_value=11,goal_role="planned")
        batch,_=collate([raw])
        torch.manual_seed(37);a=Model("active")
        torch.manual_seed(37);b=Model("detached")
        torch.manual_seed(37);base=V73()
        self.assertTrue(all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items()))
        d=base(**batch)
        y=goal_role_targets([raw])
        for m in (a,b):
            x=m(**batch)
            self.assertTrue(all(torch.equal(v,x[k]) for k,v in d.items()))
            ce,r=goal_role_loss(x,y)
            (ce+F.cross_entropy(x["pointer_logits"],torch.tensor([1]))).backward()
            self.assertEqual(r["labeled_rows"],1)
            self.assertGreater(m.goal_role[0].weight.grad.abs().sum(),0)
            self.assertGreater(m.role_binding.weight.grad.abs().sum(),0)
        a.zero_grad()
        with torch.no_grad():a.role_binding.weight.fill_(1.)
        F.cross_entropy(a(**batch)["pointer_logits"],torch.tensor([1])).backward()
        self.assertGreater(a.goal_role[0].weight.grad.abs().sum(),0)
