import json
from pathlib import Path
import unittest

import torch

from train_fraction_scope_factor import Factor,batch,freeze,make,seal
from train_fraction_word_router import ADD,SUB


class ScopeFactorTests(unittest.TestCase):
    def test_frozen_paired_scope_keeps_request(self):
        d=freeze()
        for a,b in zip(d["compatibility_twins"][::2],d["compatibility_twins"][1::2]):
            self.assertEqual(a[0].split(" <break> ")[1],b[0].split(" <break> ")[1])
            self.assertEqual(a[4],b[4])
            self.assertNotEqual(a[5],b[5])
        expected=json.loads((Path(__file__).resolve().parents[1]/"reports/neural-fraction-scope-factor-seal.json").read_text())
        self.assertEqual({k:seal(d[k]) for k in d},expected)

    def test_independent_branches_do_not_receive_other_segment(self):
        model=Factor().eval()
        d=[make(312,ADD,True,0,1,0),make(312,ADD,False,0,1,0),
           make(312,SUB,True,0,1,0)]
        x,p,n,*_=batch(d)
        joint,intent,scope,*_=model.details(x,p,n)
        self.assertTrue(torch.equal(intent[0],intent[1]))
        self.assertTrue(torch.equal(scope[0],scope[2]))
