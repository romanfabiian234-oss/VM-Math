import unittest

import torch

from adaptive_anchor_pointer import AnchorPointer
from value_word_binder import SPECIAL, encode


class AdaptiveAnchorPointerTest(unittest.TestCase):
    def test_single_occurrence_matches_first_anchor_exactly(self):
        v={a:i for i,a in enumerate(SPECIAL)}
        x,*_=encode("Blue cards cost $3. Green cards cost $4. There were 5 and the receipts were $19.",
                    ("blue cards","green cards"),v)
        q=torch.tensor(x[None],dtype=torch.long)
        torch.manual_seed(37)
        m=AnchorPointer(len(v)).eval()
        with torch.inference_mode():
            a=m(q,"first");b=m(q,"nearest")
        for z,p in zip(a,b):self.assertTrue(torch.equal(z,p))
