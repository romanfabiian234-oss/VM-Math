"""Narrow replay safety and independently comparable receipt semantics."""
from fractions import Fraction as Q
from pathlib import Path
import unittest

import numpy as np

from audit_adaptive_rational_input import load_stack
from audit_width_receipt import canonical_check,equality,replay
from train_signed_register_route import arrays
from width_receipt_kernel import execute_receipt


def lanes(values,w=24):
    n=len(values);k=len(values[0])
    v=tuple((int(q<0),abs(q.numerator),q.denominator) for row in values for q in map(Q,row))
    s,a,b,_=arrays(w,[(v,())])
    return s.reshape(n,k),a.reshape(n,k,w),b.reshape(n,k,w)


class TestWidthReceipts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root=Path(__file__).resolve().parents[1]/"checkpoints"
        _,cls.b,cls.ar,*_=load_stack(root,37)

    def test_reuse_keeps_width30_stage_limit_even_with_later_cancellation(self):
        x=lanes(((10,7,2),(16777214,4097,4096),(16777214,65537,65536)))
        p=np.repeat(np.asarray([[(2,1,2),(1,0,3)]],dtype=np.int16),3,axis=0)
        a=replay(x,p,self.b,self.ar);z=execute_receipt(*x,p,self.b,self.ar,cap=30)
        self.assertTrue(equality(a,z))
        self.assertTrue(canonical_check(x,"eliminate",z))
        self.assertEqual(z["codes"].tolist(),[1,1,-3])
        self.assertEqual(z["stages"].tolist(),[-1,-1,0])
        self.assertGreater(z["reused"],0)
        self.assertLess(z["attempted_lanes"],a["attempted_lanes"])

    def test_nonwidth_fault_never_admits_partial_row(self):
        x=lanes(((Q(5,7),0),(3,1),(8,-2)))
        p=np.repeat(np.asarray([[(3,0,1)]],dtype=np.int16),3,axis=0)
        a=replay(x,p,self.b,self.ar);z=execute_receipt(*x,p,self.b,self.ar,cap=30)
        self.assertTrue(equality(a,z))
        self.assertEqual(z["fallback"],"nonwidth_narrow")
        self.assertEqual(z["codes"].tolist(),[-5,1,1])
        self.assertEqual(z["width"],24)
        for block in z["value"]:self.assertFalse(np.any(block[0]))

    def test_full_solver_receipt_matches_recorded_baseline_on_success_and_refusal(self):
        from audit_gauss_receipts import exact_wire
        from audit_learned_scaled_gauss import packed
        from learned_gauss_width_shadow import gauss_receipt
        from learned_scaled_gauss import gauss
        from pivot_risk_certificate import verify
        from pivot_risk_experiment import unit_first
        for k,m in ((4096,4097),(65536,65537)):
            values=tuple(tuple(map(Q,r)) for r in ((1,k,1),(m,(1<<24)-2,m)))
            x=packed(values,24)
            base=gauss(*x,self.b,self.ar,unit_first,promote_to=30)
            fast=gauss_receipt(*x,self.b,self.ar,unit_first,cap=30)
            self.assertTrue(exact_wire(base,fast))
            self.assertTrue(verify(x,base)["ok"])
            self.assertTrue(verify(x,fast)["ok"])
            self.assertTrue(fast["receipt_events"])
            self.assertLess(fast["calls"],base["calls"])

    def test_composed_receipt_and_shadow_preserve_the_actual_final_narrow_width(self):
        from audit_gauss_receipts import exact_wire
        from audit_learned_scaled_gauss import packed
        from learned_gauss_width_shadow import gauss_shadow,gauss_shadow_receipt
        from pivot_risk_experiment import unit_first
        from width_shadow_certificate import verify_shadow
        x=packed(tuple(tuple(map(Q,r)) for r in ((1,4096,1),(4097,(1<<24)-2,4097))),24)
        a=gauss_shadow(*x,self.b,self.ar,unit_first,cap=30)
        z=gauss_shadow_receipt(*x,self.b,self.ar,unit_first,cap=30)
        self.assertTrue(exact_wire(a,z))
        self.assertTrue(verify_shadow(x,z,30)["ok"])
        self.assertEqual(z["width"],24)
        self.assertLess(z["calls"],a["calls"])
        self.assertGreater(sum(q["reused"] for q in z["receipt_events"]),0)
