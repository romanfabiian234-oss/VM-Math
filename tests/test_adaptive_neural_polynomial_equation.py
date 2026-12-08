"""Narrow contract tests for adaptive precision; no checkpoints are loaded."""
import unittest
from unittest.mock import call,patch

from adaptive_neural_polynomial_equation import solve_adaptive
from learned_gauss_three import ERR


MODULE="adaptive_neural_polynomial_equation.solve_equation"
WORK=("compiler_alu","equation_alu","forward_alu","radical_alu","pointer_actions")


def response(status="refused",reason=None,stage=None,work=(),*,tainted=False):
    leak=object() if tainted else None
    return dict(status=status,reason=reason,failure_stage=stage,
                value=leak,solutions=[leak] if leak is not None else [],
                radical_solutions=[leak] if leak is not None else [],
                coefficients=leak,discriminant=leak,forward_verified=tainted or status=="unique",
                proof=dict(zip(WORK,work)))


class AdaptivePolynomialEquationTest(unittest.TestCase):
    def setUp(self):
        self.args=("x=2",object(),object(),object(),object())
        self.address=1729
        self.choose=lambda row: row

    def expected_call(self,width):
        wide=width==30
        return call(*self.args,width=width,root_choose=self.choose,address_seed=self.address,
                    trace_only=wide,primitive_cross=wide,monic_cross=wide)

    def solve(self,script):
        with patch(MODULE,side_effect=script) as fake:
            out=solve_adaptive(*self.args,root_choose=self.choose,address_seed=self.address)
        return out,fake.call_args_list

    def test_no_retry_on_null_or_disallowed_evidence(self):
        for stage,reason,status in (
            ("syntax",ERR[-3],"refused"),
            ("pointer",ERR[-3],"refused"),
            (None,ERR[-3],"refused"),
            ("compiler","variable_denominator","refused"),
            ("forward","zero_divisor","refused"),
            ("forward","forward_domain","refused"),
            ("compiler","pointer_or_opcode_mismatch","refused"),
            ("equation",ERR[-3]+"_approximate","refused"),
            ("equation"," "+ERR[-3],"refused"),
            ("equation",ERR[-3],"unique"),
            (None,None,"unique"),
        ):
            with self.subTest(stage=stage,reason=reason,status=status):
                first=response(status,reason,stage,work=(3,))
                out,calls=self.solve([first])
                self.assertEqual(calls,[self.expected_call(24)])
                self.assertEqual((out["status"],out["retried"]),(status,False))
                self.assertEqual([v["width"] for v in out["attempts"]],[24])

    def test_each_allowlisted_stage_retries_once_with_identical_policy(self):
        for stage in ("compiler","equation","forward"):
            with self.subTest(stage=stage):
                narrow=response(reason=ERR[-3],stage=stage,work=(3,6,5,1,2))
                success=response("unique",work=(9,7,8,2,4))
                marker=object()
                success.update(value=marker,solutions=[marker])
                out,calls=self.solve([narrow,success])
                self.assertEqual(calls,[self.expected_call(24),self.expected_call(30)])
                self.assertTrue(out["retried"])
                self.assertIs(out["value"],marker)
                self.assertEqual(out["solutions"],[marker])
                self.assertTrue(out["forward_verified"])
                self.assertEqual([v["width"] for v in out["attempts"]],[24,30])
                self.assertEqual(out["attempts"][0]["phase"],stage)
                self.assertEqual(tuple(out["attempt_totals"][k] for k in WORK),(12,13,13,3,6))
                self.assertEqual(out["proof"],success["proof"])

    def test_double_refusal_clears_every_partial_answer_and_sums_work(self):
        narrow=response(reason=ERR[-3],stage="compiler",work=(6,1,0,0,3),tainted=True)
        wide=response(reason=ERR[-3],stage="forward",work=(7,5,4,3,6),tainted=True)
        out,calls=self.solve([narrow,wide])
        self.assertEqual(calls,[self.expected_call(24),self.expected_call(30)])
        self.assertEqual((out["status"],out["reason"],out["retried"]),("refused",ERR[-3],True))
        self.assertEqual(out["failure_stage"],"forward")
        self.assertEqual(out["solutions"],[])
        self.assertEqual(out["radical_solutions"],[])
        for key in ("value","coefficients","discriminant"):
            self.assertIsNone(out[key])
        self.assertFalse(out["forward_verified"])
        for attempt in out["attempts"]:
            for key in ("value","solutions","radical_solutions","coefficients","discriminant","trace"):
                self.assertNotIn(key,attempt)
        self.assertEqual(tuple(out["attempt_totals"][k] for k in WORK),(13,6,4,3,9))
        self.assertEqual(out["attempt_totals"]["elapsed_seconds"],
                         sum(x["elapsed_seconds"] for x in out["attempts"]))
