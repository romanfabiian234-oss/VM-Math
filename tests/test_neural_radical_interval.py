from fractions import Fraction
from pathlib import Path
import unittest

from audit_adaptive_rational_input import load_stack
from audit_neural_radical_order import exact
from experimental_neural_radical_interval import pack_bound,solve_interval
from learned_radical_field import RadicalField
from learned_radical_order import compare,compare_rational_bound
from vm_inverse_policy import load_policy
from vm_math_affine_neural_expression import parser_for


class NeuralRadicalIntervalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=Path(__file__).resolve().parents[1]/"checkpoints"
        _,cls.b,cls.ar,*_=load_stack(p,37)
        cls.m,_=load_policy(p/"neural-inverse-policy-local-verified-v1-37-step450.npz")
        cls.syn=parser_for(7)

    def interval(self,e,**kw):
        return solve_interval(e,self.syn,self.m,self.b,self.ar,**kw)

    def test_open_and_closed_singleton_applies_to_exact_rational_root(self):
        kw=dict(lower="1",upper="1",lower_closed=True,upper_closed=True)
        z=self.interval("x=1/x",**kw)
        self.assertEqual(z["answers"],["1"])
        kw["upper_closed"]=False
        z=self.interval("x=1/x",**kw)
        self.assertEqual(z["status"],"none")
        self.assertTrue(z["verified"])

    def test_reversed_interval_returns_no_candidate_values(self):
        z=self.interval("x=1/x",lower="2",upper="0")
        self.assertEqual((z["status"],z["reason"],z["answers"]),("refused","reversed_interval",[]))

    def test_width_limited_difference_can_be_proved_without_storing_it(self):
        field=RadicalField(pack_bound("2",24),self.b,self.ar,fast=True)
        rhs="10335914/7139581"
        bound=pack_bound(rhs,24);lhs=(pack_bound("1/29",24),pack_bound("1",24))
        weak=compare(field,lhs,field.embed(bound),mode="wide")
        self.assertEqual((weak["status"],weak["method"]),("refused","difference"))
        strong=compare_rational_bound(field,lhs,bound)
        self.assertEqual(strong["status"],"ok")
        self.assertEqual(strong["sign"],exact(Fraction("1/29")-Fraction(rhs),1,2))
        self.assertGreater(strong["comparison_products"],0)

    def test_wide_comparison_resolves_near_rational_bound_without_approximation(self):
        z=self.interval("x+3=2/(x+3)",lower="-746639/470832",upper="-1",
                        lower_closed=True,upper_closed=True,order_mode="wide_bound")
        self.assertEqual((z["status"],z["answers"]),("none",[]))
        self.assertTrue(z["verified"])
