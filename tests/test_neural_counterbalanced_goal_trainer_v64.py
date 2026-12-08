"""V64 lineage and matched-gradient contract tests on fabricated examples."""

import copy
import unittest

import torch

from neural_paired_final_goal_v61 import Model,collate,paired_pointer_loss
from train_neural_counterbalanced_goal_v64 import (
    TWIN_MARGIN,TWIN_WEIGHT,action_loss,verify_alias_counterbalance,
)


def records():
    old,new=[],[]
    for op in ("add","sub","mul"):
        for side in (False,True):
            parent=f"{op}-{side}"
            for k in (1,2):
                common=dict(id=f"{parent}-{k}",parent=parent,depth=2,prefix_value=12,
                            expected=k,final_number_index=k,operation=op,prefix_is_left=side)
                body="A counter reads 12, and red tag 4 and blue tag 8 remain."
                ref="red" if k==1 else "blue"
                old.append(dict(common,body=body,question=f"What about {ref}?",
                                prompt=f"{body} What about {ref}?",family=op,provenance={}))
                body2=body.replace("red","amber").replace("blue","teal")
                ref2="amber" if k==1 else "teal"
                new.append(dict(common,body=body2,question=f"What about {ref2}?",
                                prompt=f"{body2} What about {ref2}?",family="common",
                                provenance={"v61_family":op,"v64_domain":"common"}))
    return old,new


class ContrastTests(unittest.TestCase):
    def test_preserves_geometry_has_balanced_domain(self):
        old,new=records()
        geometry,edited,op,side=verify_alias_counterbalance(old,new)
        self.assertEqual(len(geometry),12)
        self.assertEqual(edited,12)
        self.assertEqual(op["common"],{"add":2,"sub":2,"mul":2})
        self.assertEqual(side["common"],{"left":1,"right":1})
        bad=copy.deepcopy(new)
        bad[0]["prompt"]="First "+bad[0]["prompt"]
        with self.assertRaisesRegex(ValueError,"geometry"):
            verify_alias_counterbalance(old,bad)
        bad=copy.deepcopy(new)
        for row in bad[:2]:
            row["family"]="unbalanced"
            row["provenance"]["v64_domain"]="unbalanced"
        with self.assertRaisesRegex(ValueError,"not balanced"):
            verify_alias_counterbalance(old,bad)

    def test_same_losses_only_detached_rank_gradient_differs(self):
        _,new=records()
        x,y=collate(new,arm="full",supervised=True)
        observed=[]
        for arm in ("active","detached"):
            torch.manual_seed(37);m=Model(arm)
            z=m(**x);p,_=action_loss(z,y,x["num_mask"])
            c,receipt=paired_pointer_loss(z,y[:,0],x["num_mask"],
                                         margin=TWIN_MARGIN,weight=TWIN_WEIGHT,arm=arm)
            grad=torch.autograd.grad(c,z["pointer_logits"],retain_graph=True)[0]
            observed.append((float(p),float(c),receipt,grad))
        a,b=observed
        self.assertEqual(a[:3],b[:3])
        self.assertTrue(torch.isfinite(a[3]).all() and bool(a[3].abs().sum()>0))
        self.assertFalse(bool(b[3].abs().sum()>0))


if __name__=="__main__":
    unittest.main()
