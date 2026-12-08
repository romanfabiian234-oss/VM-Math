"""Focused V81 objective equivalence and gradient checks, using invented plans."""
import unittest
import torch

from neural_grounded_dag_v79 import Model,collate,targets
from train_neural_grounded_dag_v79 import objective
from vm_dag_topological_targets_v81 import equivalent_paths
from neural_dag_order_loss_v81 import prepare_variants,order_loss

P=[dict(op="+",left=("raw",0),right=("raw",1)),
   dict(op="-",left=("raw",2),right=("raw",3)),
   dict(op="*",left=("step",0),right=("step",1))]
Q=[dict(op="+",left=("raw",0),right=("raw",1)),
   dict(op="-",left=("step",0),right=("raw",2))]


class TopologyMarginalTrainerTests(unittest.TestCase):
    def test_authored_exact_and_singleton_exact_mixed_depth(self):
        x=collate(["There are 6, 8, 4, 2. How many?","Counts were 12, 1, and 3. What remains?"])
        torch.manual_seed(37)
        z=Model("conditioned",allow_same_ref=True)(**x)
        ref,_=objective(z,targets([P,Q],x["num_mask"],allow_same_ref=True))
        var=prepare_variants([equivalent_paths(P),equivalent_paths(Q)],x["num_mask"])
        single=prepare_variants([[P],[Q]],x["num_mask"],require_complete=False)
        authored,_=order_loss(z,var,mode="authored")
        singleton,_=order_loss(z,single,mode="marginal")
        self.assertTrue(torch.equal(ref,authored))
        self.assertTrue(torch.equal(ref,singleton))
        loss,_=order_loss(z,var,mode="marginal")
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertTrue(any(bool(g.abs().sum()>0) for g in torch.autograd.grad(loss,
                        [z["left_logits"],z["right_logits"],z["operator_logits"],z["stop_logits"]])))


if __name__=="__main__":
    unittest.main()
