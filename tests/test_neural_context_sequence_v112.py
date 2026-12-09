import unittest

import torch

from neural_context_sequence_v112 import encode,pack,Model
from vm_context_group_data_v112 import batch


class ContextSequenceTests(unittest.TestCase):
    def test_control_preserves_words_sides_and_question(self):
        r=batch(37,7,24)
        changed=0
        for a in r:
            u,q=encode(a["prompt"],"ordered")
            v,s=encode(a["prompt"],"scrambled")
            self.assertEqual(q,s)
            for x,y in zip(u,v,strict=True):
                self.assertEqual(sorted(x[:6]),sorted(y[:6]))
                self.assertEqual(sorted(x[7:]),sorted(y[7:]))
                self.assertEqual(x[6],y[6])
                changed+=x!=y
        self.assertGreater(changed,0)

    def test_adjacent_queries_preserve_candidate_spans_in_both_arms(self):
        rows=batch(83,5,24)
        for arm in ("ordered","scrambled"):
            for a,b in zip(rows[::2],rows[1::2],strict=True):
                x,_=encode(a["prompt"],arm)
                y,_=encode(b["prompt"],arm)
                self.assertEqual(x,y)
                self.assertNotEqual(a["eligible"],b["eligible"])

    def test_model_produces_one_finite_score_per_candidate(self):
        rows=batch(37,1,4)
        x,q,m,y=pack(rows,"ordered",True)
        s=Model()(x,q)
        self.assertEqual(tuple(s.shape),tuple(m.shape))
        self.assertTrue(bool(torch.isfinite(s[m]).all()))
        self.assertEqual(int(y.sum()),sum(sum(r["eligible"]) for r in rows))


if __name__=="__main__":
    unittest.main()
