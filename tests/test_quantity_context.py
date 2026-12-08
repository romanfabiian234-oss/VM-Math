import unittest

import torch

from learned_operation_triplets import OperationTriplets
from learned_quantity_context import QuantityContext
from train_constant_planner import batch


class QuantityContextTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vocab=["<pad>","<unk>","<q>","shop","packs","7","boxes",".","market","stocks","8","chairs"]
        cls.x,cls.p,cls.m,*_=batch([([2,3,4,5,6,7,8,9,10,11,7],[3,8],[])],[0])

    def test_zero_residual_keeps_base_outputs_bitwise(self):
        torch.manual_seed(21)
        base=OperationTriplets(len(self.vocab),True,True).eval()
        for mode in ("global","local"):
            candidate=QuantityContext(self.vocab,mode).eval()
            candidate.load_state_dict(base.state_dict(),strict=False)
            with torch.inference_mode():
                b=base(self.x,self.p,self.m,3,with_cube=True)
                c=candidate(self.x,self.p,self.m,3,with_cube=True)
            self.assertTrue(all(torch.equal(u,v) for u,v in zip(b,c,strict=True)))

    def test_pooling_is_matched_and_local_tracks_the_number(self):
        a=QuantityContext(self.vocab,"local")
        b=QuantityContext(self.vocab,"global")
        b.load_state_dict(a.state_dict())
        lx,mask=a.span_views(self.x,self.p,self.m)
        gx,m2=b.span_views(self.x,self.p,self.m)
        self.assertTrue(torch.equal(mask,m2))
        self.assertEqual(int(mask.sum()),2)
        self.assertFalse(torch.equal(lx[0,0],lx[0,1]))
        self.assertTrue(torch.equal(gx[0,0],gx[0,1]))
        self.assertTrue(torch.allclose(gx[0,0],(lx[0,0]+lx[0,1])/2))
        pool,actual,_=a.planner_context(self.x,self.p,self.m)
        with torch.no_grad():
            decoder=a.span_project(lx).detach()
        (actual*decoder*mask[...,None]).sum().backward()
        self.assertGreater(abs(float(a.span_gain.grad)),1.)

    def test_number_at_sentence_edge_can_have_no_lexical_window(self):
        a=QuantityContext(self.vocab,"local")
        x,p,m,*_=batch([([2,7,5,7,8,9,10,11,7],[2,6],[])],[0])
        view,ok=a.span_views(x,p,m)
        self.assertFalse(bool(ok[0,0]))
        self.assertTrue(bool(ok[0,1]))
        self.assertFalse(bool(view[0,0].any()))
