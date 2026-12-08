"""Independent exact, no-checkpoint tests for the bounded rewrite certificate."""

from fractions import Fraction
import unittest

from neural_rational_rewrite_diagnostic import normalize_row, verify


FINISH = {"op": "finish"}


def clear(pole):
    return {"op": "clear", "pole": pole}


def row(left, right):
    """Each term [a,b,c,d] independently means (a*x+b)/(c*x+d)."""
    return {"left": left, "right": right}


class NeuralRationalRewriteDiagnosticTest(unittest.TestCase):
    def assert_refusal(self, result):
        self.assertEqual(result["status"], "refused", result)
        self.assertFalse(result.get("roots"), result)

    def test_identity_retains_original_removable_hole(self):
        source = row([[1, -3, 1, -3]], [[0, 1, 0, 1]])
        result = verify(source, [clear("3"), FINISH])
        self.assertEqual(result["status"], "identity", result)
        self.assertEqual(result["excluded"], ["3"])
        self.assertFalse(result.get("roots"))

    def test_only_cleared_polynomial_root_can_be_an_original_pole(self):
        # 0/(x−3)=x−3 is undefined at 3 and false everywhere else.
        source = row([[0, 0, 1, -3]], [[1, -3, 0, 1]])
        result = verify(source, [clear("3"), FINISH])
        self.assertEqual(result["status"], "none", result)
        self.assertEqual(result["excluded"], ["3"])
        self.assertFalse(result.get("roots"))

    def test_genuine_root_survives_excluding_other_cleared_root(self):
        # 0/(x−3)=x−5 has cleared roots 3 and 5 but only 5 survives.
        source = row([[0, 0, 1, -3]], [[1, -5, 0, 1]])
        result = verify(source, [clear("3"), FINISH])
        self.assertEqual(result["status"], "unique", result)
        self.assertEqual(result["roots"], ["5"])
        self.assertEqual(result["excluded"], ["3"])

    def test_uncertified_multiplier_and_incomplete_proof_fail_atomically(self):
        source = row([[1, -3, 1, -3]], [[0, 1, 0, 1]])
        for steps in (
            [FINISH],
            [clear("4"), FINISH],
            [clear("3"), clear("4"), FINISH],
            [clear("3"), clear("3"), FINISH],
            [clear("3")],
        ):
            with self.subTest(steps=steps):
                self.assert_refusal(verify(source, steps))

    def test_sign_and_scale_alias_keeps_exact_fractional_pole(self):
        # (2x−3)/(2x−3) and (6−4x)/(6−4x) have one common hole, 3/2.
        a = row([[2, -3, 2, -3]], [[0, 1, 0, 1]])
        b = row([[-4, 6, -4, 6]], [[0, 1, 0, 1]])
        both = row(a["left"], b["left"])
        for source in (a, b, both):
            with self.subTest(source=source):
                self.assertEqual(set(normalize_row(source)), {Fraction(3, 2)})
                result = verify(source, [clear("3/2"), FINISH])
                self.assertEqual(result["status"], "identity", result)
                self.assertEqual(result["excluded"], ["3/2"])
        self.assert_refusal(verify(both, [clear("3/2"), clear("3/2"), FINISH]))

    def test_unsupported_product_and_identically_zero_denominator(self):
        for invalid in (
            row([[0, 1, [1, -2], [1, -3]]], [[0, 1, 0, 1]]),
            row([[0, 1, 1, -5, 6]], [[0, 1, 0, 1]]),
            row([[0, 0, 0, 0]], [[0, 1, 0, 1]]),
        ):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    normalize_row(invalid)
                self.assert_refusal(verify(invalid, [FINISH]))

    def test_large_distinct_poles_require_bounded_proof_arithmetic(self):
        # Each input is short. Expanding the cleared difference already
        # needs a constant of magnitude 1,799,970,000 (> 24 bits).
        source = row([[29999, 30000, 1, -30000]], [[30000, 29999, 1, 30000]])
        self.assert_refusal(verify(source, [clear("-30000"), clear("30000"), FINISH]))


if __name__ == "__main__":
    unittest.main()
