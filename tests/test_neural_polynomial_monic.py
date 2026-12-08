"""Learned monic normalization, exact reconstruction and atomic fallback."""
from fractions import Fraction
from pathlib import Path
import unittest

import numpy as np

from experimental_neural_radical_interval import pack_bound
from learned_polynomial_monic import normalize_monic
from learned_polynomial_pointer_trace import WidthArithmetic


class NeuralPolynomialMonicTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from audit_adaptive_rational_input import load_stack

        directory=Path(__file__).resolve().parents[1]/"checkpoints"
        _,cls.backend,cls.routes,*_=load_stack(directory,37)

    def registers(self,*values,width=24):
        return tuple(pack_bound(str(x),width) for x in values)

    def alu(self,width=24):
        runtime=WidthArithmetic(self.backend,self.routes,width)
        def apply(op,left,right,stage):
            return runtime.dispatch(op,(left,),(right,))[0]
        return apply

    @staticmethod
    def decode(x):
        sign,num,den=x
        def decode_bits(b):
            return int("".join(str(int(t)) for t in b),2)
        return Fraction((-1 if sign else 1)*decode_bits(num),decode_bits(den))

    @staticmethod
    def freeze_input(coefficients):
        return tuple((int(sign),num.tobytes(),den.tobytes()) for sign,num,den in coefficients)

    def test_signed_noninteger_leading_coefficient_reconstructs(self):
        original=self.registers("-3/2","9/4","-15/8")
        before=self.freeze_input(original)
        normalized,receipt=normalize_monic(original,self.backend,self.alu())
        self.assertEqual((receipt["status"],receipt["reason"]),("normalized",None),receipt)
        self.assertEqual([self.decode(v) for v in normalized],
                         [Fraction(1),-Fraction(3,2),Fraction(5,4)])
        self.assertEqual((receipt["divide_calls"],receipt["multiply_calls"],receipt["reconstructed"]),
                         (2,3,3))
        self.assertEqual(self.freeze_input(original),before)

    def test_overflow_returns_exact_original_tape_object(self):
        # B/A is 4097^2 = 16,785,409, larger than the uint24 bound.
        original=self.registers("1/4097","4097","1")
        before=self.freeze_input(original)
        out,receipt=normalize_monic(original,self.backend,self.alu())
        self.assertIs(out,original)
        self.assertEqual((receipt["status"],receipt["reason"]),("refused","overflow"),receipt)
        self.assertEqual((receipt["divide_calls"],receipt["multiply_calls"],receipt["reconstructed"]),
                         (1,0,0))
        self.assertEqual(self.freeze_input(original),before)

    def test_wrong_final_reconstruction_does_not_leak_partial_normalization(self):
        original=self.registers("-3/2","9/4","-15/8")
        before=self.freeze_input(original); real=self.alu()
        defective=self.registers("1")[0]
        def corrupt(op,left,right,stage):
            if stage==("monic_rebuild",2):
                for a in (*left[1:],*right[1:]):
                    self.assertFalse(a.flags.writeable)
                    with self.assertRaises(ValueError):
                        a[0] ^= np.uint8(1)
                return defective
            return real(op,left,right,stage)
        out,receipt=normalize_monic(original,self.backend,corrupt)
        self.assertIs(out,original)
        self.assertEqual((receipt["status"],receipt["reason"]),("refused","monic_reconstruction_failure"),receipt)
        self.assertEqual((receipt["divide_calls"],receipt["multiply_calls"],receipt["reconstructed"]),
                         (2,3,2))
        self.assertEqual(self.freeze_input(original),before)

    def test_unit_leading_coefficient_performs_no_alu_writes(self):
        original=self.registers("1","-3/4","7/5")
        def forbidden(*_):
            self.fail("A=1 should not call the ALU")
        out,receipt=normalize_monic(original,self.backend,forbidden)
        self.assertIs(out,original)
        self.assertEqual((receipt["status"],receipt["reason"]),("unchanged_unit",None))
        self.assertEqual((receipt["divide_calls"],receipt["multiply_calls"],receipt["reconstructed"]),
                         (0,0,0))
