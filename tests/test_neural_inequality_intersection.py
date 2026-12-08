"""Atomic intersection regressions, including exact alias closure."""
from pathlib import Path
import unittest
from unittest.mock import patch

from experimental_neural_inequality_intersection import solve_intersection
from expression_eval import Unsupported


MODULE = "experimental_neural_inequality_intersection."


class IntersectionFailureTest(unittest.TestCase):
    def test_right_source_refusal_never_publishes_left_region(self):
        left = dict(status="ok", components=[dict(lower=None, upper=None,
                    lower_closed=False, upper_closed=False)])
        with patch(MODULE+"solve_inequality", side_effect=[left, Unsupported("bad_right")]) as source, \
                patch(MODULE+"rational_compare", side_effect=AssertionError("unexpected compare")):
            out = solve_intersection("left", "right", None, None, None, None)
        self.assertEqual(source.call_count, 2)
        self.assertEqual(out["source_status"], {"left":"ok","right":"refused"})
        self.assertEqual(out["reason"], "right_uncertified:bad_right")
        self.assertEqual((out["status"], out["components"], out["proof"]["steps"]), ("refused", [], 0))

    def test_late_comparison_failure_discards_first_completed_component(self):
        def endpoint(x):
            return dict(kind="rational", value=x)
        def interval(a,b):
            return dict(lower=a, upper=b, lower_closed=True, upper_closed=True)
        zero=endpoint(0)
        left = dict(status="ok", components=[interval(zero,endpoint(1)),
                                             interval(endpoint(2),endpoint(3))])
        right = dict(status="ok", components=[interval(zero,endpoint(10))])
        calls=[]
        def compare(x,y,_):
            calls.append((x,y))
            if (x,y)==(2,0):
                raise Unsupported("forced_cut_comparison_failure")
            return (x>y)-(x<y),1
        with patch(MODULE+"solve_inequality", side_effect=[left,right]), \
                patch(MODULE+"rational_compare", side_effect=compare):
            out = solve_intersection("left", "right", None, None, None, None)
        self.assertEqual(calls, [(1,10),(0,1),(2,0)])
        self.assertEqual(out["source_status"], {"left":"ok","right":"ok"})
        self.assertEqual(out["proof"]["steps"], 2)
        self.assertEqual((out["status"],out["reason"],out["components"]),
                         ("refused","forced_cut_comparison_failure",[]))


class IntersectionLearnedSmokeTest(unittest.TestCase):
    def test_closed_touches_across_distinct_radical_aliases(self):
        from audit_adaptive_rational_input import load_stack
        from experimental_neural_rational_inequality import _endpoint
        from vm_inverse_policy import load_policy
        from vm_math_affine_neural_expression import parser_for
        from vm_neural_inequality_oracle import equal_cut
        from vm_root_digit_policy import compile_policy,load_policy as load_digit

        p=Path(__file__).resolve().parents[1]/"checkpoints"
        _,backend,routes,*_=load_stack(p,37)
        model,_=load_policy(p/"neural-inverse-policy-context-verified-v1-37-step450.npz")
        net,_=load_digit(p/"neural-root-digit-fit-v1-37-step300.npz")
        digits=compile_policy(net)
        z=solve_intersection("2/x>=x","8/(2*x)<=2*x",parser_for(7),model,backend,routes,
                             width=24,root_choose=lambda row:digits[row],primitive_cross=True,engine="sparse")
        self.assertEqual((z["status"],z["reason"]),("ok",None))
        self.assertEqual(len(z["components"]),2)
        for sign,point in zip((-1,1),z["components"],strict=True):
            self.assertTrue(point["lower_closed"] and point["upper_closed"])
            self.assertIs(point["lower"],point["upper"],"one representative for a proven touch")
            self.assertTrue(equal_cut(_endpoint(point["lower"]),(0,sign,2)),point)
        self.assertGreater(z["proof"]["radical_comparisons"],0)
