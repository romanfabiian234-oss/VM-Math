import unittest

import torch

from learned_paired_context import PairedContext


class PairedContextTests(unittest.TestCase):
    def setUp(self):
        self.v=["<pad>","<unk>","<question>","1","2",".","?","mia","has","how","many","left","!","boxes"]
    def test_extracts_query_but_never_discards_number_mentions(self):
        x=torch.tensor([[2,7,8,3,5,4,13,5,9,10,11,6]])
        m=PairedContext(self.v,"split")
        valid=torch.tensor([[True]])
        numeric=torch.tensor([[3]])
        story,query=m.views(x,numeric,valid)
        self.assertEqual(story[0,3].item(),3)
        self.assertEqual(query[0,:5].tolist(),[2,9,10,11,6])
        a,b=m.views(x,torch.tensor([[9]]),valid)
        self.assertTrue(torch.equal(a,x) and torch.equal(b,x))

    def test_control_and_treatment_have_identical_shapes(self):
        a=PairedContext(self.v,"whole")
        b=PairedContext(self.v,"split")
        b.load_state_dict(a.state_dict())
        x=torch.tensor([[2,7,8,3,13,5,9,10,11,6]])
        p=torch.tensor([[3]])
        valid=torch.ones_like(p,dtype=torch.bool)
        for m in (a,b):
            op,l,r,cube=m(x,p,valid,4,with_cube=True)
            self.assertEqual(op.shape,(1,4,5))
            self.assertTrue(torch.isfinite(cube).all())
