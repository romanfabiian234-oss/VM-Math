"""Synthetic V73 context, exact parity and selective-gradient checks."""
import unittest

import torch
from torch.nn import functional as F

from neural_event_decision_roles_v73 import Model,collate,event_role_loss,event_role_targets
from neural_final_action_local_v58 import Model as V58


class EventDecisionTest(unittest.TestCase):
    def test_exact_init_and_real_role_path(self):
        rows=[dict(prompt="Ana accepted 4. Ana rejected 6. Bo planned 8. What applies to Ana?",
                   prefix_value=5)]
        z,_=collate(rows)
        torch.manual_seed(17);a=Model("active")
        torch.manual_seed(17);b=Model("detached")
        torch.manual_seed(17);old=V58()
        self.assertTrue(all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items()))
        x=a(**z);prior=old(**z)
        self.assertTrue(all(torch.equal(v,x[k]) for k,v in prior.items()))
        self.assertEqual(x["event_role_logits"].shape,(1,3,3))
        F.cross_entropy(x["pointer_logits"],torch.tensor([0])).backward()
        self.assertGreater(a.role_to_pointer.weight.grad.abs().sum(),0)
        with torch.no_grad():
            a.role_to_pointer.weight.copy_(torch.tensor([[1.,-1.,0.]]))
        self.assertFalse(torch.equal(a(**z)["pointer_logits"],prior["pointer_logits"]))
        a.role_weight=0.
        self.assertTrue(all(torch.equal(v,a(**z)[k]) for k,v in prior.items()))

    def test_mask_and_detached_control(self):
        z=torch.zeros(1,4,3,requires_grad=True)
        m=torch.tensor([[True,True,True,False]])
        y=event_role_targets([{"event_roles":["accepted",None,"planned"]}],m)
        a,x=event_role_loss(z,y,num_mask=m)
        b,w=event_role_loss(z,y,num_mask=m,arm="detached")
        self.assertTrue(torch.equal(a,b));self.assertEqual(x,w)
        g=torch.autograd.grad(a,z,retain_graph=True)[0]
        self.assertGreater(g[0,0].abs().sum(),0);self.assertFalse(g[0,1].any());self.assertFalse(g[0,3].any())
        self.assertFalse(torch.autograd.grad(b,z)[0].any())
        with self.assertRaises(ValueError):
            event_role_targets([{3:"rejected"}],m)
