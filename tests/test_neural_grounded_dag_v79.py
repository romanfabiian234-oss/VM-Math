"""Compact synthetic checks for all-soft DAG planning and fail-closed STOP."""
import unittest

import torch

from neural_grounded_dag_v79 import Model,choose,collate,plan_loss,targets


class GroundedDAGTest(unittest.TestCase):
    def setUp(self):
        self.raw=collate(["Ana had 8. She gained 5 and spent 2. How many remain?"])
        self.plan=[[dict(op="+",left=("raw",0),right=("raw",1)),
                    dict(op="-",left=("step",0),right=("raw",2))]]

    def test_matched_init_soft_rollout_supervision_and_future_mask(self):
        torch.manual_seed(19);a=Model("conditioned")
        torch.manual_seed(19);b=Model("neutral")
        self.assertTrue(all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items()))
        y=targets(self.plan,self.raw["num_mask"])
        self.assertEqual(y["left"][0,1],3)
        self.assertEqual(y["stop"].tolist(),[[0,1,-1,-1]])
        for model in (a,b):
            z=model(**self.raw)
            self.assertEqual(z["left_logits"].shape,(1,4,7))
            self.assertFalse(z["candidate_mask"][0,0,3:].any())
            self.assertEqual(z["candidate_mask"][0,2,3:].tolist(),[True,True,False,False])
            value,parts=plan_loss(z,y);value.backward()
            self.assertGreater(model.cell.weight_hh.grad.abs().sum(),0)
            self.assertGreater(model.right_query.weight.grad.abs().sum(),0)

    def test_actual_dynamic_stop_and_strict_future(self):
        a=Model(allow_same_ref=False)
        count=[]
        def termination_hook(_m,_inp,out):
            count.append(1)
            return out.new_tensor([[1.,0.] if len(count)==1 else [0.,1.]])
        h=a.termination.register_forward_hook(termination_hook)
        with torch.inference_mode():
            z=a(**self.raw,dynamic=True)
        h.remove()
        self.assertEqual(z["runtime_steps"],len(count))
        receipt=choose(z,3,allow_same_ref=False)
        self.assertEqual(receipt["status"],"selected")
        self.assertEqual(len(receipt["plan"]),2)
        self.assertTrue(all(x["left"]!=x["right"] for x in receipt["plan"]))
        bad=z["candidate_mask"].clone();bad[0,0,3]=True
        self.assertEqual(choose({**z,"candidate_mask":bad},3)["reason"],"invalid_future_slot_mask")

    def test_repeated_raw_and_prior_refs_are_explicitly_supported(self):
        raw=collate(["Ana has 8 and wonders how many remain."])
        plan=[[dict(op="+",left=("raw",0),right=("raw",0)),
               dict(op="+",left=("step",0),right=("step",0))]]
        y=targets(plan,raw["num_mask"],allow_same_ref=True)
        self.assertEqual(y["left"].tolist(),[[0,1,-1,-1]])
        self.assertTrue(torch.equal(y["left"],y["right"]))
        with self.assertRaises(ValueError):
            targets(plan,raw["num_mask"],allow_same_ref=False)
        m=Model(allow_same_ref=True)
        z=m(**raw)
        z["left_logits"]=torch.tensor([[[10.,0.,0.,0.,0.],[0.,10.,0.,0.,0.]]])
        z["right_logits"]=z["left_logits"].clone()
        z["candidate_mask"]=z["candidate_mask"][:,:2]
        z["operator_logits"]=torch.tensor([[[1.,0.,0.],[1.,0.,0.]]])
        z["stop_logits"]=torch.tensor([[[1.,0.],[0.,1.]]])
        self.assertEqual(choose(z,1,allow_same_ref=True)["plan"],plan[0])
        self.assertEqual(choose(z,1,allow_same_ref=False)["reason"],"too_few_references_for_policy")
