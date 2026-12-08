from fractions import Fraction as Q
from pathlib import Path
from random import Random
import unittest

import numpy as np

from audit_adaptive_rational_input import load_stack
from audit_learned_scaled_gauss import packed, unpack
from four_op_register_runtime import execute
from fused_row_scratch import fused_subtract
from train_signed_register_route import arrays


ROOT = Path(__file__).resolve().parents[1] / "checkpoints"


def ordinary(x, b, ar):
    plan = np.broadcast_to(np.array([[2, 1, 2], [1, 0, 3]]), (len(x[0]), 2, 3))
    return execute(*x, plan, b, ar)


def decoded(v):
    return tuple(z[0] for z in unpack((v[0][:, None], v[1][:, None], v[2][:, None])))


class FusedRowScratchTest(unittest.TestCase):
    def test_wider_scratch_can_cancel_to_same_stored_width(self):
        a, b = 2**18+1, 2**18+3
        raw = ((Q(1,a),Q(1,a),Q(b-a,b)),(-Q(1,a),Q(1,a),-Q(b-a,b)))
        x = packed(raw, 30)
        for seed in (37,83):
            _, backend, ar, *_ = load_stack(ROOT, seed)
            self.assertEqual(tuple(ordinary(x,backend,ar)[3]),(-3,-3))
            self.assertEqual(tuple(fused_subtract(*x,backend,ar,scratch_cap=36)[1]),(-3,-3))
            v,k,c = fused_subtract(*x,backend,ar,scratch_cap=40)
            self.assertEqual(tuple(k),(1,1))
            self.assertEqual(v[1].shape,(2,30))
            self.assertEqual(decoded(v),(Q(1,b),-Q(1,b)))
            self.assertEqual(c["wide_bit_products"],6)

    def test_signed_fractions_match_staged_execution_without_overflow(self):
        r = Random(1917)
        raw = tuple(tuple(Q(r.randrange(-31,32),r.randrange(1,24)) for _ in range(3)) for _ in range(36))
        triples = tuple((int(q<0),abs(q.numerator),q.denominator) for row in raw for q in row)
        s,n,d,_ = arrays(24,[(triples,())])
        x = (s.reshape(-1,3),n.reshape(-1,3,24),d.reshape(-1,3,24))
        _, b, ar, *_ = load_stack(ROOT,37)
        v,k,_ = fused_subtract(*x,b,ar,scratch_cap=24)
        z = ordinary(x,b,ar)
        self.assertTrue(np.all(k==1))
        self.assertEqual(decoded(v),tuple(a-b*c for a,b,c in raw))
        for left,right in zip(v,z[:3],strict=True):
            np.testing.assert_array_equal(left,right)

    def test_bad_denominator_and_final_overflow_never_leak_a_value(self):
        a,b=2**18+1,2**18+3
        raw = ((Q(0),Q(1,a),Q(1,b)),(Q(0),Q(0),Q(0)))
        s,n,d = packed(raw,30)
        d[1,0] = 0
        _, backend, ar, *_ = load_stack(ROOT,37)
        z,k,_=fused_subtract(s,n,d,backend,ar,scratch_cap=48)
        self.assertEqual(tuple(k),(-3,-1))
        self.assertTrue(all(not k.any() for k in z))
