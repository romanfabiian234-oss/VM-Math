"""Matched V102 lexical inputs/gradients; no evaluation fixtures."""
import unittest
import torch
from neural_text_digit_selection_v99 import Model as V99, collate as base_collate
from neural_text_group_lexical_v102 import Model,collate
from train_neural_text_group_lexical_v102 import gold_targets,objective,score_row
from vm_text_digit_group_twins_v101 import batch


class TextGroupLexicalTrainerTests(unittest.TestCase):
    def test_rotates_only_features_and_both_gradients_live(self):
        rows=batch(37,1,24);texts=[r["prompt"] for r in rows]
        torch.manual_seed(37);original=V99()(**base_collate(texts))
        a,c=[collate(texts,arm=arm) for arm in ("active","control")]
        self.assertTrue(all(torch.equal(v,c[k]) for k,v in a.items() if k!="lexical_features"))
        f,g=a["lexical_features"],c["lexical_features"]
        self.assertFalse(torch.equal(f,g))
        for i,mask in enumerate(a["num_mask"]):
            self.assertEqual(sorted(map(tuple,f[i,mask].tolist())),sorted(map(tuple,g[i,mask].tolist())))
        states=[]
        for arm,x in zip(("active","control"),(a,c),strict=True):
            torch.manual_seed(37);m=Model(arm);z=m(**x)
            self.assertTrue(all(torch.equal(z[k],v) for k,v in original.items()))
            loss,r=objective(z,gold_targets(rows,x["num_mask"]),x["num_mask"]);loss.backward()
            self.assertTrue(bool(m.lexical_gain.grad.abs()>0))
            self.assertEqual(r["rows"],24)
            self.assertEqual(score_row(m,rows[0]),score_row(m,{"prompt":texts[0]}))
            states.append(m.state_dict())
        self.assertTrue(all(torch.equal(v,states[1][k]) for k,v in states[0].items()))


if __name__=="__main__":
    unittest.main()
