"""V90 paired-pointer loss scale and masks, with no authentic/held data."""
import unittest
import torch

from neural_dag_joint_pointers_v90 import Model,collate,targets
from train_neural_dag_joint_pointers_v90 import objective,score_row
from train_neural_grounded_dag_v79 import objective as v79_objective

TEXT="The stock starts at 8, gains 4, and sells 2. What remains?"
PATH=[dict(op="+",left=("raw",0),right=("raw",0)),
      dict(op="-",left=("step",0),right=("raw",2))]


class JointPointerTrainerTests(unittest.TestCase):
    def test_split_and_joint_pointer_scales_agree_at_additive_initialization(self):
        x=collate([TEXT])
        y=targets([PATH],x["num_mask"],allow_same_ref=True)
        models=[]
        for arm in ("active","control"):
            torch.manual_seed(37)
            m=Model(arm,allow_same_ref=True)
            z=m(**x)
            loss,stats=objective(z,y)
            original,initial=v79_objective(z,y)
            self.assertAlmostEqual(float(loss),float(original),places=5)
            self.assertAlmostEqual(stats["pointer_ce"],initial["pointer_ce"],places=5)
            self.assertEqual(stats["labeled_actions"],2)
            loss.backward()
            self.assertTrue(any(p.grad is not None and bool(p.grad.abs().sum()>0) for p in m.parameters()))
            self.assertIn("path",score_row(m,{"prompt":TEXT}))
            models.append(m.state_dict())
        self.assertTrue(all(torch.equal(t,models[1][k]) for k,t in models[0].items()))

    def test_disallowed_future_joint_mask_rejected(self):
        m=Model("active")
        x=collate([TEXT])
        y=targets([PATH],x["num_mask"],allow_same_ref=True)
        z=m(**x)
        z["joint_mask"]=z["joint_mask"].clone()
        z["joint_mask"][0,0,0,-1]=True
        with self.assertRaisesRegex(ValueError,"joint candidate mask"):
            objective(z,y)


if __name__=="__main__":
    unittest.main()
