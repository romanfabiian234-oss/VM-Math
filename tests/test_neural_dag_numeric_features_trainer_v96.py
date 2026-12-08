"""Matched V96 scratch setup and authentic-value control on invented text."""
import unittest
import torch

from neural_dag_joint_pointers_v90 import Model as Base,collate as base_collate
from neural_dag_numeric_features_v96 import Model,collate,targets
from train_neural_dag_numeric_features_v96 import objective,score_row

TEXT="Stock starts at 8, gains 4, and sells 2. What remains?"
PATH=[dict(op="+",left=("raw",0),right=("raw",1)),
      dict(op="-",left=("step",0),right=("raw",2))]


class NumericFeaturesTrainerTests(unittest.TestCase):
    def test_aligned_and_rotated_initial_parity_and_live_gradient(self):
        torch.manual_seed(37)
        baseline=Base("active",allow_same_ref=True)
        expected=baseline(**base_collate([TEXT]))
        features=[]; previous=None
        for arm in ("active","control"):
            torch.manual_seed(37)
            m=Model(arm,allow_same_ref=True)
            if previous is not None:
                self.assertTrue(all(torch.equal(v,previous[k]) for k,v in m.state_dict().items()))
            previous=m.state_dict()
            x=collate([TEXT],arm=arm)
            features.append(x["numeric_features"])
            y=targets([PATH],x["num_mask"],allow_same_ref=True)
            out=m(**x)
            self.assertTrue(all(torch.equal(out[k],v) for k,v in expected.items()))
            loss,stats=objective(out,y)
            self.assertEqual(stats["labeled_actions"],2)
            loss.backward()
            extra=[p.grad for k,p in m.named_parameters() if k not in baseline.state_dict()]
            self.assertTrue(any(g is not None and bool(g.abs().sum()>0) for g in extra))
            self.assertIn("path",score_row(m,{"prompt":TEXT}))
            bad=score_row(m,{"prompt":"The lot holds 128 crates and gains 2. How many?"})
            self.assertIsNone(bad["path"])
            self.assertEqual(bad["reason"],"raw_literal_outside_0_127")
            self.assertEqual(bad["model_steps"],0)
        self.assertFalse(torch.equal(*features))
        self.assertEqual(sorted(map(tuple,features[0][0].tolist())),sorted(map(tuple,features[1][0].tolist())))


if __name__=="__main__":
    unittest.main()
