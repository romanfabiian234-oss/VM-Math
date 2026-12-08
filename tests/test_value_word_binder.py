import unittest
import torch

from value_word_binder import SPECIAL,encode,regular_forms,recover


class ValueWordBinderTest(unittest.TestCase):
    def test_money_cents_and_aliases_preserve_original_spans(self):
        v={n:i for i,n in enumerate(SPECIAL)}
        q="The shop sold 18 cards. A blue card cost $1.75. Green cards cost 85 cents each. Receipts were $24.30."
        t,u,p,s=encode(q,("blue cards","green cards"),v,aliases=True)
        self.assertEqual(list(p.values()),[18,175,85,2430])
        self.assertEqual([q[i:j] for i,j in s.values()],["18","$1.75","85 cents","$24.30"])
        self.assertIn("city ticket",regular_forms("city tickets"))
        with self.assertRaisesRegex(ValueError,"ambiguous anchor"):
            encode(q,("blue cards","blue card"),v,aliases=True)
        with self.assertRaisesRegex(ValueError,"signed"):
            encode(q.replace("18","-18"),("blue cards","green cards"),v,aliases=True)
        logits=torch.zeros((len(t),5))
        for k,i in enumerate(p):logits[i,k]=20
        self.assertEqual(recover(logits,torch.tensor([0.,1.]),torch.tensor(u),p,"pointer")[0],(18,175,85,2430))
