"""Scoped and immutable receipts for syntactically constant expression nodes."""
from fractions import Fraction
from operator import add, mul, sub, truediv
import unittest

import numpy as np

from learned_polynomial_constant_certificate import constant_receipts,forward_with_constants


def literal(n):
    return (int(n<0),np.array([int(b) for b in f"{abs(n):08b}"],dtype=np.uint8),
            np.array([0,0,0,0,0,0,0,1],dtype=np.uint8))


class TinyArithmetic:
    zero=literal(0)
    literal=staticmethod(literal)

    @staticmethod
    def absent(value):
        return not np.any(value[1])


def lifted(z):
    s,n,d=z
    def integer(v):
        return int("".join(str(int(x)) for x in v),2)
    return Fraction((-1 if s else 1)*integer(n),integer(d))


OPS=(add,sub,mul,truediv)


def step(i,op,l,r):
    return dict(node=i,op=op,left=l,right=r)


def raw(x):
    return literal(x),literal(0),literal(0)


class NeuralPolynomialConstantCertificateTest(unittest.TestCase):
    def setup_rows(self):
        # (3+4)*(x-x); the product is identically zero but not x-free.
        g=[(-1,-1,-1,31),(-1,-1,-1,3),(-1,-1,-1,4),(0,1,2,0),(1,0,0,0),(2,3,4,0)]
        a=[step(3,0,1,2),step(4,1,0,0),step(5,2,3,4)]
        c=[dict(t,coefficients=raw(v)) for t,v in zip(a,(7,0,0),strict=True)]
        return g,a,c

    def test_reuses_only_x_free_subtree_and_replays_canceled_variable(self):
        g,a,c=self.setup_rows()
        cache=constant_receipts(g,a,c,TinyArithmetic())
        self.assertEqual(list(cache),[3])
        self.assertEqual(lifted(cache[3]),7)
        applied=[]
        def apply(op,l,r):
            applied.append((op,l,r))
            return OPS[op](l,r)
        out,skipped=forward_with_constants(g,a,Fraction(-5,7),Fraction,apply,cache,lifted)
        self.assertEqual((out,skipped),(0,1))
        self.assertEqual(applied,[(1,Fraction(-5,7),Fraction(-5,7)),(2,7,0)])

    def test_rejects_mismatched_graph_and_action_even_if_result_same(self):
        g,a,c=self.setup_rows()
        cache=constant_receipts(g,a,c,TinyArithmetic())
        forged=list(g);forged[1]=(-1,-1,-1,4);forged[2]=(-1,-1,-1,3)
        def forbidden(*_):
            self.fail("refuse changed provenance before numeric replay")
        with self.assertRaisesRegex(ValueError,"constant_receipt_trace_mismatch"):
            forward_with_constants(forged,a,0,Fraction,forbidden,cache,lifted)
        wrong=[dict(a[0],left=2,right=1),*a[1:]]
        with self.assertRaisesRegex(ValueError,"pointer_or_opcode_mismatch"):
            forward_with_constants(g,wrong,0,Fraction,forbidden,cache,lifted)
        tampered=[dict(c[0],op=2),*c[1:]]
        with self.assertRaisesRegex(ValueError,"constant_compile_provenance"):
            constant_receipts(g,a,tampered,TinyArithmetic())
        reordered=[a[1],a[0],a[2]]
        with self.assertRaisesRegex(ValueError,"constant_receipt_trace_mismatch"):
            forward_with_constants(g,reordered,0,Fraction,forbidden,cache,lifted)

    def test_receipt_is_defensively_immutable_after_source_mutation(self):
        g,a,c=self.setup_rows()
        cache=constant_receipts(g,a,c,TinyArithmetic())
        value=c[0]["coefficients"][0]
        value[1][...]=0
        value[2][...]=0
        self.assertEqual(lifted(cache[3]),7)
        with self.assertRaises(TypeError):
            cache[3]=literal(2)
        for bits in cache[3][1:]:
            self.assertFalse(bits.flags.writeable)
            with self.assertRaises(ValueError):
                bits.setflags(write=True)

    def test_zero_divisor_cannot_be_bypassed_by_alleged_constant_receipt(self):
        g=[(-1,-1,-1,3),(-1,-1,-1,0),(3,0,1,0)]
        a=[step(2,3,0,1)]
        c=[dict(a[0],coefficients=raw(0))]
        with self.assertRaisesRegex(ValueError,"constant_division_by_zero"):
            constant_receipts(g,a,c,TinyArithmetic())

    def test_radical_lift_keeps_original_nonconstant_result(self):
        # sqrt(2)+(5-2). Domain values are pairs (p,q) for p+q sqrt(2).
        g=[(-1,-1,-1,31),(-1,-1,-1,5),(-1,-1,-1,2),(1,1,2,0),(0,0,3,0)]
        a=[step(3,1,1,2),step(4,0,0,3)]
        c=[dict(a[0],coefficients=raw(3)),dict(a[1],coefficients=raw(0))]
        cache=constant_receipts(g,a,c,TinyArithmetic())
        def pair_apply(op,l,r):
            return tuple(OPS[op](u,v) for u,v in zip(l,r,strict=True))
        def scalar_lift(z):
            return lifted(z),Fraction(0)
        def number(n):
            return Fraction(n),Fraction(0)
        x=Fraction(0),Fraction(1)
        full=forward_with_constants(g,a,x,number,pair_apply,{},scalar_lift)
        reused=forward_with_constants(g,a,x,number,pair_apply,cache,scalar_lift)
        self.assertEqual(full,((Fraction(3),Fraction(1)),0))
        self.assertEqual(reused,(full[0],1))
