"""Regression obligations for the opt-in polynomial equation runtime."""
from fractions import Fraction
from pathlib import Path
import unittest
from unittest.mock import patch

from experimental_neural_polynomial_equation import load_compiler, solve_equation
import experimental_neural_polynomial_equation as polynomial
from expression_eval import Unsupported


class NeuralPolynomialEquationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from audit_adaptive_rational_input import load_stack
        from vm_math_affine_neural_expression import parser_for

        stack=Path(__file__).resolve().parents[1]/"checkpoints"
        _,cls.backend,cls.routes,*_=load_stack(stack,37)
        model=load_compiler(stack/"neural-poly-pointer-v1-local-37-step350-weights.npz")
        cls.model=model[0] if isinstance(model,tuple) else model
        cls.syntax=parser_for(7)

    def run_equation(self,q):
        return solve_equation(q,self.syntax,self.model,self.backend,self.routes,width=24)

    def assert_atomic_refusal(self,result):
        self.assertEqual(result["status"],"refused",result)
        self.assertTrue(result["reason"])
        self.assertEqual(result["solutions"],[])
        self.assertEqual(result["radical_solutions"],[])
        self.assertIsNone(result["discriminant"])
        self.assertIsNone(result.get("coefficients"))
        self.assertIsNone(result.get("value"))
        self.assertFalse(result["forward_verified"])

    @staticmethod
    def answer(register):
        sign,num,den=register
        def decode(x):
            return int("".join(str(int(bit)) for bit in x),2)
        return Fraction((-1 if sign else 1)*decode(num),decode(den))

    def test_identity_none_and_repeated_root_are_distinct(self):
        identity=self.run_equation("x=x")
        none=self.run_equation("x+1=x")
        repeated=self.run_equation("(x-1)*(x-1)=0")
        self.assertEqual((identity["status"],none["status"],repeated["status"]),
                         ("identity","none","unique"),(identity,none,repeated))
        for z in (identity,none):
            self.assertEqual(z["solutions"],[])
            self.assertEqual(z["radical_solutions"],[])
        self.assertEqual([self.answer(a) for a in repeated["solutions"]],[Fraction(1)])
        self.assertTrue(repeated["forward_verified"])

    def test_true_cubic_and_original_variable_denominator_refuse(self):
        for q in ("(1)/(x-1)=2","(x*x)*x=1","-x=2","x+31=1"):
            with self.subTest(equation=q):
                self.assert_atomic_refusal(self.run_equation(q))

    def test_native_alu_failure_publishes_no_coefficients_or_roots(self):
        with patch.object(polynomial.Arithmetic,"dispatch",side_effect=ValueError("forced_alu_overflow")) as fail:
            result=self.run_equation("x*x=4")
        self.assertTrue(fail.called)
        self.assert_atomic_refusal(result)
        self.assertIn("forced_alu_overflow",result["reason"])

    def test_second_root_certificate_failure_discards_first_root(self):
        complete=self.run_equation("x*x=4")
        self.assertEqual(complete["status"],"two",complete)
        self.assertEqual(sorted(self.answer(a) for a in complete["solutions"]),[-2,2])
        actual=polynomial._forward
        seen=[]
        def then_refuse(*a,**k):
            if len(seen)==2:
                raise Unsupported("forced_second_root_certificate_failure")
            value=actual(*a,**k)
            seen.append(value)
            return value
        with patch.object(polynomial,"_forward",side_effect=then_refuse) as f:
            result=self.run_equation("x*x=4")
        self.assertEqual(f.call_count,3,"fail only after two original-side proofs")
        self.assertEqual(len(seen),2)
        self.assert_atomic_refusal(result)
        self.assertIn("forced_second_root_certificate_failure",result["reason"])
