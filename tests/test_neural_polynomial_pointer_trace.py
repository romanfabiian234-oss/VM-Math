"""Independent checks for width-independent policy and narrow/wide execution."""
from fractions import Fraction
from pathlib import Path
import unittest
from unittest.mock import patch

from learned_polynomial_pointer_trace import MAX, replay_coefficients, select_trace, verify_trace


def step(node,op,left,right):
    return dict(node=node,op=op,left=left,right=right)


GRAPH=((-1,-1,-1,31),(-1,-1,-1,2),(0,0,1,0))
GOOD=[step(2,0,0,1)]


class TraceProvenanceTest(unittest.TestCase):
    def test_checks_wrong_live_address_and_opcode_independently(self):
        self.assertEqual(tuple(GOOD),verify_trace(GRAPH,GOOD))
        for actions in ([step(2,0,1,0)],[step(2,1,0,1)]):
            with self.subTest(actions=actions), self.assertRaisesRegex(ValueError,"pointer_or_opcode_mismatch"):
                verify_trace(GRAPH,actions)
        with self.assertRaisesRegex(ValueError,"premature_stop"):
            verify_trace(GRAPH,[])

    def test_selector_stop_is_not_forced_past_premature_policy_stop(self):
        import torch
        class StopsImmediately:
            start=torch.zeros(1)

            def key(self,codes):
                return None

            def stage(self,meta,can,live,h):
                scores=torch.zeros((1,MAX+1))
                scores[0,MAX]=1.
                return scores,h

            def arguments(self,*_):
                raise AssertionError("no arguments on STOP")

        out=select_trace(StopsImmediately(),GRAPH,719)
        self.assertEqual((out["status"],out["reason"],out["actions"],out["stop"]),
                         ("refused","premature_stop",[],True))


class WidthSeparatedReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from audit_adaptive_rational_input import load_stack

        cls.stack=Path(__file__).resolve().parents[1]/"checkpoints"
        _,cls.backend,cls.routes,*_=load_stack(cls.stack,37)

    @staticmethod
    def decode(x):
        sign,num,den=x
        def binary(bits):
            return int("".join(str(int(b)) for b in bits),2)
        return Fraction((-1 if sign else 1)*binary(num),binary(den))

    def test_corrupted_or_incomplete_trace_is_refused_before_any_alu(self):
        for path,reason in (([step(2,0,0,0)],"pointer_or_opcode_mismatch"),([],"premature_stop")):
            with self.subTest(path=path):
                r=replay_coefficients(GRAPH,path,self.backend,self.routes,width=30)
                self.assertEqual((r["status"],r["reason"],r["alu_calls"]),("refused",reason,0))
                self.assertIsNone(r["coefficients"])
                self.assertEqual(r["actions"],[])

    def test_exact_same_trace_refuses_24_and_completes_30(self):
        # 30^2, 30^4, then 30^5=24,300,000: last coefficient alone exceeds width24.
        nodes=((-1,-1,-1,30),(2,0,0,0),(2,1,1,0),(2,2,0,0))
        path=[step(1,2,0,0),step(2,2,1,1),step(3,2,2,0)]
        low=replay_coefficients(nodes,path,self.backend,self.routes,width=24)
        high=replay_coefficients(nodes,path,self.backend,self.routes,width=30)
        self.assertEqual((low["status"],low["reason"],low["failure_action"]),("refused","overflow",2))
        self.assertIsNone(low["coefficients"])
        self.assertEqual(low["actions"],path[:2],"no partial coefficient survives failure")
        self.assertEqual((high["status"],high["reason"],high["width"]),("ok",None,30))
        self.assertEqual([self.decode(a) for a in high["coefficients"]],[24300000,0,0])
        self.assertEqual(high["alu_calls"],3)
        for item,action in zip(high["actions"],path,strict=True):
            self.assertEqual({k:item[k] for k in action},action)

    def test_opt_in_width30_primitive_solve_uses_checked_pointer_and_forward_counts(self):
        from experimental_neural_polynomial_equation import load_compiler,solve_equation
        from vm_math_affine_neural_expression import parser_for

        m=load_compiler(self.stack/"neural-poly-pointer-v1-local-37-step350-weights.npz")
        model=m[0] if isinstance(m,tuple) else m
        syntax=parser_for(7)
        with patch("math.isqrt",side_effect=AssertionError("host integer root is not inference")), \
                patch("numpy.sqrt",side_effect=AssertionError("floating root is not inference")):
            z=solve_equation("(x*x)*2=8",syntax,model,self.backend,self.routes,width=30,
                             trace_only=True,primitive_cross=True)
        self.assertEqual((z["status"],z["reason"]),("two",None),z)
        self.assertEqual(sorted(self.decode(v) for v in z["solutions"]),[-2,2])
        self.assertTrue(z["forward_verified"])
        for v in z["solutions"]:
            self.assertEqual((len(v[1]),len(v[2])),(30,30))
        proof=z["proof"]
        self.assertEqual((proof["selected_actions"],proof["pointer_actions"],proof["compiler_alu"]), (2,2,2))
        self.assertEqual((proof["verified_roots"],proof["forward_checks"],proof["forward_alu"]), (2,2,4))
        self.assertIn("primitive",proof)
