"""V86 matched scratch initialization, supervised paths, and raw dynamic receipts."""
import unittest
import torch

from neural_dag_local_pointer_v86 import Model,collate,targets
from neural_grounded_dag_v79 import Model as Baseline
from train_neural_dag_local_pointer_v86 import ARMS,MODEL_ARMS,objective,score_row

TEXT="A shop starts with 9 lamps. It receives 5 larger lamps, later sells 3 older ones. How many lamps remain?"
PATH=[dict(op="+",left=("raw",0),right=("raw",1)),
      dict(op="-",left=("step",0),right=("raw",2))]


class LocalPointerTrainerTests(unittest.TestCase):
    def test_matched_model_has_both_live_lexical_projections_and_raw_dynamic(self):
        self.assertEqual(ARMS,("active","control"))
        batch=collate([TEXT])
        y=targets([PATH],batch["num_mask"],allow_same_ref=True)
        torch.manual_seed(37)
        base=Baseline("conditioned",allow_same_ref=True)
        original=base(**batch)
        last=None
        for arm in ARMS:
            torch.manual_seed(37)
            m=Model(MODEL_ARMS[arm],allow_same_ref=True)
            state=m.state_dict()
            if last is not None:
                self.assertTrue(all(torch.equal(v,last[k]) for k,v in state.items()))
            last=state
            out=m(**batch)
            self.assertTrue(all(torch.equal(out[k],v) for k,v in original.items()))
            loss,r=objective(out,y)
            self.assertEqual(r["labeled_actions"],2)
            loss.backward()
            extra=[p.grad for k,p in m.named_parameters() if k not in base.state_dict()]
            self.assertTrue(any(g is not None and bool(g.abs().sum()>0) for g in extra))
            self.assertEqual(score_row(m,{"prompt":TEXT}),score_row(m,{"prompt":TEXT,"path":None}))


if __name__=="__main__":
    unittest.main()
