"""Opt-in dimension and structural neural planning guards."""
from fractions import Fraction as Q
from pathlib import Path
import unittest

import numpy as np
import torch

from audit_adaptive_rational_input import load_stack
from audit_gauss_receipts import exact_wire
from audit_learned_scaled_gauss import packed
from audit_width8_transfer import demo_cases
from column_order_experiment import invert,permute_x
from column_order_model import ColumnOrderRanker,FEATURE_DIM,order_features,orders
from experimental_scaled_gauss import encode_rows
from experimental_scaled_gauss_raw import demo
from learned_gauss_width_shadow import gauss_receipt
from learned_scaled_gauss import gauss
from pivot_risk_certificate import verify
from pivot_risk_experiment import source_seal,unit_first
from width8_data import cases
from width8_order_held import cases as order_cases

ROOT=Path(__file__).resolve().parents[1]/"checkpoints"


class TestWidth8Transfer(unittest.TestCase):
    def test_committed_dimension_opt_in_and_actual_certified_8x8(self):
        n=8;rows=[[2*int(j==i) for j in range(n)]+[2*(i+2)] for i in range(n)]
        with self.assertRaises(ValueError):encode_rows(rows,24)
        sq=encode_rows(rows,24,max_size=8)
        _,b,a,*_=load_stack(ROOT,37)
        with self.assertRaises(ValueError):gauss(*sq,b,a,unit_first)
        for x in (True,8.,9):
            with self.assertRaises(ValueError):gauss(*sq,b,a,unit_first,max_size=x)
        r=gauss(*sq,b,a,unit_first,promote_to=30,max_size=8)
        q=gauss_receipt(*sq,b,a,unit_first,cap=30,max_size=8)
        self.assertTrue(exact_wire(r,q))
        self.assertFalse(verify(sq,q)["ok"])
        self.assertTrue(verify(sq,q,max_size=8)["ok"])
        self.assertEqual(q["rank"],8)
        self.assertTrue(all(len(z[3])==9 for z in q["arithmetic"]))

    def test_raw_does_not_open_dimension_without_explicit_option(self):
        variables="wxyzabcd";rows=[f"{v}={i+1}" for i,v in enumerate(variables)]
        self.assertEqual(demo(rows,variables,37,ROOT,24,False)["status"],"system_bound")
        h=demo(rows,variables,37,ROOT,24,True,max_size=8,promote_to=30,receipts=True)
        self.assertEqual(h["status"],"unique")
        self.assertEqual(h["solution"],{v:str(i+1) for i,v in enumerate(variables)})
        self.assertEqual(h["side_graphs"],16)

    def test_sealed_parents_do_not_reuse_earlier_matrices(self):
        a=cases();b=order_cases()
        self.assertEqual(source_seal(a),"cfb0a7b7b51688b3820dc5e43185eecce2eff9298f4e82b9c1fa24e8166b1295")
        self.assertEqual(source_seal(b),"bd8fe529866512261334d0b448db9ccdfe085257053e030db454a5cb5993fbc4")
        self.assertFalse({tuple(sorted(x)) for _,_,x in a}&{tuple(sorted(x)) for _,_,x in b})

    def test_column_policy_never_reads_rhs_and_remaps_address(self):
        a=demo_cases()[4][2]
        b=tuple(tuple(r[:-1])+(Q(999-j),) for j,r in enumerate(a))
        xa,xb=packed(a),packed(b)
        da,db=orders(*xa),orders(*xb)
        self.assertEqual(da,db)
        for p in da.values():
            xa0,ma=order_features(*xa,p);xb0,mb=order_features(*xb,p)
            np.testing.assert_array_equal(xa0,xb0);np.testing.assert_array_equal(ma,mb)
            self.assertEqual(xa0.shape,(8,FEATURE_DIM))
            out=ColumnOrderRanker()(torch.tensor(xa0[None]),torch.tensor(ma[None]))
            self.assertTrue(torch.isfinite(out).all())
            q=permute_x(permute_x(xa,p),invert(p,len(p)))
            for a0,b0 in zip(xa,q,strict=True):np.testing.assert_array_equal(a0,b0)

    def test_training_only_preview_distinguishes_column_construction(self):
        from column_order_active_screen import plausible
        a=tuple(tuple(map(Q,r)) for r in ((1,65536,1),(65537,65536,65537)))
        self.assertFalse(plausible(a,(0,1)))
        self.assertTrue(plausible(a,(1,0)))

    def test_enrichment_cohort_sealed_independently(self):
        from column_order_active import blind
        d=blind()
        self.assertEqual(len(d),24)
        self.assertEqual(source_seal(d),"f6c215f85caaf4a292e210cb1e9a974df598728a01adddc124999f735ead60d2")
        a={tuple(sorted(r)) for _,_,r in cases()+order_cases()}
        self.assertFalse(a&{tuple(sorted(r)) for _,_,r in d})
