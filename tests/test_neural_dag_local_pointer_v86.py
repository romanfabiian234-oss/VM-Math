"""Focused raw locality, pointer mask and executed STOP checks."""
import unittest

import torch

from neural_dag_local_pointer_v86 import Model,choose,collate,plan_loss,targets
from neural_grounded_dag_v79 import Model as V79


class LocalDAGTest(unittest.TestCase):
    def test_same_global_bag_but_different_physical_scope(self):
        m=Model()
        token=torch.arange(9,dtype=torch.float32)[None,:,None].expand(1,9,16)
        mask=torch.ones(1,9,dtype=torch.bool)
        pos=torch.tensor([[1,7,0]]);present=torch.tensor([[True,True,False]])
        x=m.local_pointer.summaries(token,mask,pos,present,"local")
        g=m.local_pointer.summaries(token,mask,pos,present,"global")
        self.assertFalse(torch.equal(x[0,0],x[0,1]))
        self.assertTrue(torch.equal(g[0,0],g[0,1]))
        # Swap entire lexical neighborhoods at the same raw source locations;
        # the global summary and physical score mask must persist.
        rev=token.flip(1)
        y=m.local_pointer.summaries(rev,mask,pos,present,"local")
        self.assertTrue(torch.equal(x[:,[1,0,2]],y))
        self.assertTrue(torch.equal(g,m.local_pointer.summaries(rev,mask,pos,present,"global")))
        self.assertFalse(y[0,2].any())

    def test_matched_parity_gradient_and_two_four_stop(self):
        x=collate(["Ana had 8 pears. Bought 5 hats and spent 2 tokens. How many now?"])
        torch.manual_seed(5);a=Model("active")
        torch.manual_seed(5);b=Model("detached")
        torch.manual_seed(5);base=V79("conditioned")
        self.assertTrue(all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items()))
        raw=base(**x)
        py=targets([[dict(op="+",left=("raw",0),right=("raw",1)),
                     dict(op="-",left=("step",0),right=("raw",2))]],x["num_mask"])
        for m in (a,b):
            z=m(**x);self.assertTrue(all(torch.equal(v,z[k]) for k,v in raw.items()))
            loss,_=plan_loss(z,py);loss.backward()
            self.assertGreater(m.local_pointer.project.weight.grad.abs().sum(),0)
        for depth in (2,4):
            calls=[]
            def hook(_m,_i,z):
                calls.append(1)
                return z.new_tensor([[0.,1.] if len(calls)==depth else [1.,0.]])
            h=a.termination.register_forward_hook(hook)
            with torch.inference_mode():z=a(**x,dynamic=True)
            h.remove()
            self.assertEqual(z["runtime_steps"],depth)
            self.assertEqual(len(calls),depth)
            self.assertEqual(len(choose(z,3)["plan"]),depth)
            self.assertFalse(z["candidate_mask"][0,0,3:].any())
