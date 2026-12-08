"""V87 matched raw pair loss affects only the active arm."""
import unittest
import torch

from neural_dag_local_pointer_v86 import Model,collate,targets
from train_neural_dag_counterfactual_v87 import (
    PAIR_WEIGHT,matched_loss,pair_draw,pair_indices,validate_pairs,
)
from vm_dag_counterbalanced_pairs_v87 import training_rows


class CounterfactualTrainerTests(unittest.TestCase):
    def test_active_gradient_and_exact_control_ce_on_true_pairs(self):
        rows=training_rows(37,parents=216)
        counts=validate_pairs(rows,[])
        self.assertEqual(counts["synthetic_pairs"],216)
        p=pair_draw(37,1,216)
        self.assertEqual(len(set(p)),4)
        sample=[rows[2*i+j] for i in p for j in (0,1)]
        x=collate([r["prompt"] for r in sample])
        y=targets([r["path"] for r in sample],x["num_mask"],allow_same_ref=True)
        model=Model("active",allow_same_ref=True)
        out=model(**x)
        both={k:matched_loss(out,y,pair_indices(0),k) for k in ("active","control")}
        self.assertEqual(both["active"][1],both["control"][1])
        a,m=both["active"]; c,_=both["control"]
        self.assertAlmostEqual(float(a-c),PAIR_WEIGHT*m["pair_loss"],places=6)
        logits=[out["left_logits"],out["right_logits"]]
        g,h=[torch.autograd.grad(l,logits,retain_graph=True) for l in (a,c)]
        self.assertTrue(any(bool((i-j).abs().sum()>0) for i,j in zip(g,h)))


if __name__=="__main__":
    unittest.main()
