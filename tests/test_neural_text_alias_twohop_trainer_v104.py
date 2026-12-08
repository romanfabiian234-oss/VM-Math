"""V104 only operator-position alignment of new lexical descriptors differs."""
import unittest
import torch
from neural_text_group_lexical_v102 import Model as V102,collate as base
from neural_text_alias_twohop_v104 import Model,collate
from train_neural_text_alias_twohop_v104 import gold_targets,objective,score_row
from vm_text_digit_alias_bridges_v103 import batch


class AliasTwohopTrainerTests(unittest.TestCase):
    def test_same_v103_text_and_v102_features_with_live_twohop_alignment(self):
        rows=batch(37,1,24,arm="active");texts=[r["prompt"] for r in rows]
        a,b=[collate(texts,arm=arm) for arm in ("active","control")]
        self.assertTrue(all(torch.equal(v,b[k]) for k,v in a.items() if k!="twohop_features"))
        f,g=a["twohop_features"],b["twohop_features"]
        self.assertFalse(torch.equal(f,g))
        for i,mask in enumerate(a["num_mask"]):
            self.assertEqual(sorted(map(tuple,f[i,mask].tolist())),sorted(map(tuple,g[i,mask].tolist())))
        torch.manual_seed(37);old=V102("active")(**base(texts,arm="active"))
        states=[]
        for arm,x in zip(("active","control"),(a,b),strict=True):
            torch.manual_seed(37);m=Model(arm);z=m(**x)
            self.assertTrue(all(torch.equal(z[k],v) for k,v in old.items()))
            loss,r=objective(z,gold_targets(rows,x["num_mask"]),x["num_mask"]);loss.backward()
            self.assertTrue(bool(m.twohop_gain.grad.abs()>0))
            self.assertEqual(r["rows"],24)
            self.assertEqual(score_row(m,rows[0]),score_row(m,{"prompt":texts[0]}))
            states.append(m.state_dict())
        self.assertTrue(all(torch.equal(v,states[1][k]) for k,v in states[0].items()))


if __name__=="__main__":
    unittest.main()
