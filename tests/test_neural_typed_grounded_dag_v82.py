"""Small parity and causal typed-routing checks, no corpus reads."""
import unittest

import torch

from neural_grounded_dag_v79 import Model as V79
from neural_typed_grounded_dag_v82 import (
    Model,choose,collate,reference_type_loss,reference_type_targets,targets,
)


class TypedDAGTest(unittest.TestCase):
    def setUp(self):
        self.raw=collate(["Ana had 8. Gained 5 and spent 2. How many now?"])

    def test_exact_zero_parity_and_real_type_gradient(self):
        torch.manual_seed(37);a=Model("active")
        torch.manual_seed(37);b=Model("detached")
        torch.manual_seed(37);neutral=Model(type_weight=0.)
        torch.manual_seed(37);base=V79("conditioned")
        self.assertTrue(all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items()))
        old=base(**self.raw);z=neutral(**self.raw)
        self.assertTrue(all(torch.equal(v,z[k]) for k,v in old.items()))
        x,y=a(**self.raw),b(**self.raw)
        self.assertTrue(torch.equal(x["left_logits"][:,0],y["left_logits"][:,0]))
        self.assertFalse(torch.equal(x["left_logits"][:,1],y["left_logits"][:,1]))
        path=[[dict(op="+",left=("raw",0),right=("raw",1)),
               dict(op="-",left=("step",0),right=("raw",2))]]
        labels=reference_type_targets(targets(path,self.raw["num_mask"]),self.raw["num_mask"])
        self.assertEqual(labels["left"].tolist(),[[0,1,-1,-1]])
        for m,out in ((a,x),(b,y)):
            loss,_=reference_type_loss(out,labels);loss.backward(retain_graph=True)
            self.assertGreater(m.left_type.weight.grad.abs().sum(),0)
        g=torch.autograd.grad(x["left_logits"][0,1,3],a.left_type.weight,allow_unused=True)[0]
        h=torch.autograd.grad(y["left_logits"][0,1,3],b.left_type.weight,allow_unused=True)[0]
        self.assertGreater(g.abs().sum(),0);self.assertIsNone(h)

    def test_dynamic_early_stop_hides_future_types(self):
        a=Model()
        calls=[]
        def stop(_m,_x,z):
            calls.append(1);return z.new_tensor([[1.,0.] if len(calls)==1 else [0.,1.]])
        h=a.termination.register_forward_hook(stop)
        with torch.inference_mode():z=a(**self.raw,dynamic=True)
        h.remove()
        self.assertEqual(z["runtime_steps"],2)
        self.assertEqual(z["type_mask"].tolist(),[[[True,False],[True,True]]])
        self.assertTrue((z["left_type_logits"][0,0,1]<-1e8).item())
        self.assertEqual(choose(z,3)["status"],"selected")
