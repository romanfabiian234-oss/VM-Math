"""Proof and fallback checks for optional learned row scaling."""
from fractions import Fraction as Q
from pathlib import Path
import unittest

import numpy as np

from audit_adaptive_rational_input import load_stack
from audit_learned_primitive_rows import certify_rows
from audit_learned_scaled_gauss import packed,unpack
from learned_primitive_rows import primitive_rows


ROOT=Path(__file__).resolve().parents[1]/"checkpoints"


class TestLearnedPrimitiveRows(unittest.TestCase):
    def test_actual_learned_conversion_and_zero_row_at_seven(self):
        n=7;A=[[Q(0)]*(n+1) for _ in range(n)]
        A[0][0],A[0][1],A[0][-1]=Q(-2,3),Q(4,9),Q(2,9)
        A[1][1],A[1][-1]=Q(2),Q(6)
        x=packed(tuple(map(tuple,A)),24);_,b,ar,*_=load_stack(ROOT,37)
        with self.assertRaises(ValueError):primitive_rows(*x,b)
        z=primitive_rows(*x,b,max_size=8);res=z["registers"];q=unpack(res)
        self.assertEqual(z["status"],"ok")
        self.assertEqual((q[0][0],q[0][1],q[0][-1]),(-3,2,1))
        self.assertEqual((q[1][1],q[1][-1]),(1,3))
        self.assertTrue(all(np.array_equal(a[2],j[2]) for a,j in zip(x,res,strict=True)))
        self.assertTrue(all(w["equivalent"] for w in certify_rows(x,res)))

    def test_overflow_rows_keep_original_bits_and_never_widen(self):
        x=packed(((Q(1,251),Q(1,253),Q(3)),(Q(0),Q(1),Q(1))),8)
        _,b,ar,*_=load_stack(ROOT,37)
        z=primitive_rows(*x,b);y=z["registers"]
        self.assertEqual(y[1].shape[-1],8)
        self.assertEqual(z["rows"][0]["status"],"overflow")
        for u,v in zip(x,y,strict=True):np.testing.assert_array_equal(u[0],v[0])
