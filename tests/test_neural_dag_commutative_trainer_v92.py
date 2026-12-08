"""V92 pair support is only swapped for true +/* labels."""
import unittest
import torch

from neural_dag_joint_pointers_v90 import Model,collate,targets
from train_neural_dag_commutative_v92 import objective,canonical_objective

TEXT="Stock begins at 8, then handles 4 and 2. What remains?"
P=[dict(op="+",left=("raw",0),right=("raw",1)),
   dict(op="-",left=("step",0),right=("raw",2))]


class DagCommutativeTrainerTests(unittest.TestCase):
    def test_control_is_original_loss_and_gradient_exact(self):
        x=collate([TEXT]); y=targets([P],x["num_mask"],allow_same_ref=True)
        z=Model("active",allow_same_ref=True)(**x)
        old,_=canonical_objective(z,y)
        control,_=objective(z,y,"control")
        active,stats=objective(z,y,"active")
        self.assertTrue(torch.equal(old,control))
        self.assertLess(float(active),float(control))
        heads=[z["joint_logits"],z["operator_logits"],z["stop_logits"]]
        a,b,c=[torch.autograd.grad(f,heads,retain_graph=True) for f in (old,control,active)]
        self.assertTrue(all(torch.equal(u,v) for u,v in zip(a,b)))
        self.assertTrue(torch.equal(a[1],c[1]) and torch.equal(a[2],c[2]))
        self.assertFalse(torch.equal(a[0],c[0]))
        self.assertAlmostEqual(float(control-active),.5*(stats["joint_pair_ce"]-stats["commutative_pair_ce"]),places=5)


if __name__=="__main__":
    unittest.main()
