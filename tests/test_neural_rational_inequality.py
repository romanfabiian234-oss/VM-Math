from pathlib import Path
import unittest

from audit_adaptive_rational_input import load_stack
from experimental_neural_rational_inequality import solve_inequality,_endpoint
from vm_inverse_policy import load_policy
from vm_math_affine_neural_expression import parser_for
from vm_neural_inequality_oracle import verify_inequality


class NeuralRationalInequalityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=Path(__file__).resolve().parents[1]/"checkpoints"
        _,cls.b,cls.ar,*_=load_stack(p,37)
        cls.m,_=load_policy(p/"neural-inverse-policy-local-verified-v1-37-step450.npz")
        cls.syn=parser_for(7)

    def check(self,expression):
        z=solve_inequality(expression,self.syn,self.m,self.b,self.ar)
        self.assertEqual(z["status"],"ok")
        proof=dict(status="solved",cuts=[_endpoint(x["point"]) for x in z["points"]],
                   open_truth=[x["selected"] for x in z["intervals"]],
                   cut_truth=[x["selected"] for x in z["points"]])
        self.assertTrue(verify_inequality(expression,proof)["ok"])
        return z

    def test_identity_does_not_restore_canceled_original_hole(self):
        z=self.check("1/(1/x)<=x")
        self.assertEqual([x["selected"] for x in z["intervals"]],[True,True])
        self.assertEqual([_endpoint(x) for x in z["excluded_cuts"]],["0"])

    def test_two_irrational_limits_plus_rational_pole(self):
        z=self.check("x>=2/x")
        self.assertEqual([i["selected"] for i in z["intervals"]],[False,True,False,True])
        self.assertEqual([i["selected"] for i in z["points"]],[True,False,True])

    def test_shared_numerator_root_and_pole_is_never_an_included_point(self):
        z=self.check("x<=0/x")
        self.assertTrue(z["points"][0]["excluded"])
        self.assertEqual(z["points"][0]["numerator_multiplicity"],2)
        self.assertFalse(z["points"][0]["selected"])

    def test_invalid_scope_does_not_return_any_cells(self):
        z=solve_inequality("x+x>1",self.syn,self.m,self.b,self.ar)
        self.assertEqual((z["status"],z["points"],z["intervals"]),("refused",[],[]))
