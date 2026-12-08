"""Boundary and cancellation checks for the opt-in wide cross-field comparison."""
from fractions import Fraction
from pathlib import Path
import unittest

import numpy as np

from audit_adaptive_rational_input import load_stack
from experimental_neural_radical_interval import pack_bound
from learned_radical_crossfield import compare_crossfields_wide
from learned_radical_field import RadicalField
from vm_neural_inequality_oracle import _compare, _cut


class NeuralCrossRadicalWideTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p = Path(__file__).resolve().parents[1] / "checkpoints"
        _, cls.backend, cls.routes, *_ = load_stack(p, 37)

    def pair(self, values, width=24):
        p, q, d = (pack_bound(str(v), width) for v in values)
        return (p, q), RadicalField(d, self.backend, self.routes, fast=True)

    def check(self, a, b, want, w=24):
        left, fd = self.pair(a, w)
        right, fe = self.pair(b, w)
        self.assertEqual(_compare(_cut(a), _cut(b)), want, "independent exact order")
        for lhs, lf, rhs, rf, expected in ((left, fd, right, fe, want),
                                           (right, fe, left, fd, -want)):
            z = compare_crossfields_wide(lhs, lf, rhs, rf)
            self.assertEqual((z["status"], z["sign"], z["reason"]), ("ok", expected, None), z)
            self.assertGreaterEqual(z["scratch_max_bits"], 0)
            self.assertLessEqual(z["scratch_max_bits"], z["scratch_cap_bits"])

    def test_tight_exact_positive_after_radical_cancellation_at_each_width(self):
        for w in (24, 30):
            m = (1 << w) - 1
            # Radicals cancel; sign is that of 1/(m*(m-1)), smaller
            # than one backing register can hold as a reduced fraction.
            with self.subTest(width=w):
                self.check((Fraction(m-1, m), 2, 2),
                           (Fraction(m-2, m-1), 1, 8), 1, w)

    def test_nonzero_center_with_opposing_signs_and_different_squares(self):
        for expected, left, right in [
            (-1, (1, 1, 2), (0, 1, 7)),
            (1, (2, -1, 2), (0, -1, 7)),
            (-1, (-2, 1, 2), (0, 1, 7)),
        ]:
            with self.subTest(left=left, right=right):
                self.check(left, right, expected)

    def test_exact_alias_with_rational_radicands_and_negative_coefficients(self):
        self.check((Fraction(-7, 3), -3, Fraction(2, 5)),
                   (Fraction(-7, 3), -1, Fraction(18, 5)), 0)

    def test_zero_coefficients_and_same_field_cancellation(self):
        self.check((1, 0, 2), (Fraction(1, 2), 0, 7), 1)
        self.check((0, 1, 2), (1, 0, 7), 1)
        self.check((2, 1, 2), (2, 1, 2), 0)

    def test_mixed_width_and_zero_denominator_refuse_without_partial_sign(self):
        left, fd = self.pair((0, 1, 2), 24)
        right30, fe30 = self.pair((0, 1, 7), 30)
        result = compare_crossfields_wide(left, fd, right30, fe30)
        self.assertEqual((result["status"], result["sign"]), ("refused", None))
        right, fe = self.pair((0, 1, 7), 24)
        sign, num, den = right[0]
        right = ((sign, num, np.zeros_like(den)), right[1])
        result = compare_crossfields_wide(left, fd, right, fe)
        self.assertEqual((result["status"], result["sign"]), ("refused", None))
