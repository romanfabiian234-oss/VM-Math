"""Independent exact controls for the masked polynomial trial."""
from pathlib import Path
import unittest
from unittest.mock import patch

from experimental_neural_masked_polynomial import parse_skeleton,solve_masked
from expression_eval import Unsupported


def points(*pairs):
    return [dict(x=str(x),y=str(y)) for x,y in pairs]


class MaskedPolynomialGrammarTest(unittest.TestCase):
    def test_rejects_noncontiguous_duplicate_and_unsourced_mask_syntax(self):
        for text in ("(x @1 1)","((x @0 1) @0 2)","((x @0 1) @2 2)",
                     "x @0 1","((x / 3) @0 1)","(x @0 31)","(x @0 -1)","(x + 1)"):
            with self.subTest(text=text),self.assertRaises(Unsupported):
                parse_skeleton(text)


class MaskedPolynomialLearnedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from audit_adaptive_rational_input import load_stack

        stack=Path(__file__).resolve().parents[1]/"checkpoints"
        _,cls.backend,cls.routes,*_=load_stack(stack,37)

    def solve(self,skeleton,observations,*,method="memo",width=24,choices=None):
        return solve_masked(skeleton,["+", "-", "*"] if choices is None else choices,observations,
                            self.backend,self.routes,method=method,width=width)

    def result(self,r,status,answers):
        self.assertEqual(r["status"],status,r)
        self.assertEqual([list(a) for a in r["answers"]],answers,r)

    def test_unique_none_and_negative_rational_observations(self):
        self.result(self.solve("((x @0 1) @1 2)",points((-1,2),(0,3),(3,6))),
                    "unique",[["+","+"]])
        self.result(self.solve("(x @0 2)",points(("1/2","-3/2"),(1,-1))),
                    "unique",[["-"]])
        self.result(self.solve("(x @0 2)",points((0,8),(1,9))),"none",[])

    def test_identical_full_polynomial_does_not_merge_distinct_vectors(self):
        # +2-2 and -2+2 are the same polynomial, not just identical
        # observations. Both physical fillings therefore remain answers.
        r=self.solve("((x @0 2) @1 2)",points((0,0),(1,1),(3,3)))
        self.result(r,"ambiguous",[["+","-"],["-","+"]])

    def test_real_late_overflow_discards_earlier_matching_vector(self):
        text="(((30 * 30) * (30 * 30)) @0 (x + 30))"
        obs=points((0,810030))
        # Put successful + before failing *. The × assignment produces
        # 24,300,000 at x=0, beyond the current width24 contract.
        self.result(self.solve(text,obs,choices=["+"]), "unique",[["+"]])
        for mode in ("exhaustive","memo"):
            with self.subTest(mode=mode):
                low=self.solve(text,obs,method=mode,width=24,choices=["+","*"])
                self.result(low,"refused",[])
                self.assertIn("overflow",low["reason"])
                self.assertEqual(low["proof"]["assignment_count"],2)
                self.assertEqual(low["proof"]["matched_assignments"],0)

    def test_late_failed_comparison_never_publishes_earlier_match(self):
        # The first assignment is an exact packed match. Its later competitor
        # needs a rational comparison; fail that comparison, not admission.
        with patch("experimental_neural_masked_polynomial.rational_compare",
                   side_effect=Unsupported("forced_comparison_overflow")) as fail:
            r=self.solve("(x @0 2)",points((3,5)),choices=["+","*"])
        self.assertEqual(fail.call_count,1)
        self.result(r,"refused",[])
        self.assertEqual(r["reason"],"forced_comparison_overflow")
        self.assertEqual(r["proof"]["assignments_checked"],1)
        self.assertEqual(r["proof"]["matched_assignments"],0)

    def test_memo_and_reference_candidate_signatures_are_semantically_equal(self):
        text="(((x @0 5) @1 3) + (2 * 4))"
        for obs in (points((0,5),(2,15),(4,25)), points((0,8),(3,8)),points((0,51),(1,60))):
            with self.subTest(obs=obs):
                a=self.solve(text,obs,method="exhaustive")
                b=self.solve(text,obs,method="memo")
                self.assertNotEqual(a["status"],"refused",a)
                self.assertEqual((a["status"],a["answers"]),(b["status"],b["answers"]))
                self.assertEqual(a["proof"]["assignment_count"],9)
                self.assertEqual(b["proof"]["assignments_checked"],9)
                self.assertGreater(b["proof"]["memo_hits"],0)
                self.assertLess(b["proof"]["alu_calls"],a["proof"]["alu_calls"])
