from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from audit_adaptive_rational_input import load_stack
from experimental_neural_inverse import format_value
from experimental_neural_mobius import solve
from vm_inverse_policy import load_policy
from vm_math_affine_neural_expression import parser_for
from vm_neural_mobius_oracle import classify


class NeuralMobiusTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack=Path(__file__).resolve().parents[1]/"checkpoints"
        _,cls.b,cls.ar,*_=load_stack(stack,37)
        cls.net,_=load_policy(stack/"neural-inverse-policy-local-verified-v1-37-step450.npz")
        cls.syntax=parser_for(7)

    def test_pinned_independent_panel_has_exact_forward_labels(self):
        f=Path(__file__).resolve().parent/"fixtures/vm_neural_mobius_blind.json"
        raw=f.read_bytes()
        self.assertEqual(sha256(raw).hexdigest(),"e78abc3ac77065c4381c10b989cd6e270bfe67e7011608d7776a57898aff449c")
        for d in json.loads(raw):
            r=classify(d["equation"])
            self.assertEqual(r["status"],d["status"])
            if d["answer"] is not None:
                self.assertEqual(r["answer"],Fraction(d["answer"]))

    def test_fast_path_does_not_skip_original_forward_domain(self):
        eq="1/(1/(x-2))=3*x-6"
        a=solve(eq,self.syntax,self.net,self.b,self.ar)
        b=solve(eq,self.syntax,self.net,self.b,self.ar,identity_fast=True)
        self.assertEqual((a["status"],a["reason"]),("refused","forward_domain"))
        self.assertEqual((b["status"],b["reason"]),("refused","forward_domain"))
        self.assertIsNone(b["value"])
        self.assertGreater(b["identity_skips"],0)
        self.assertTrue(all(x["status"]!="identity" for x in b["trace"] if x["stage"][0]=="forward"))

    def test_wrong_neural_action_is_rejected_not_replaced_by_host(self):
        with patch("experimental_neural_mobius.predict_routes",side_effect=lambda _,path:[5]*len(path)):
            z=solve("x+2=2*x",self.syntax,self.net,self.b,self.ar)
        self.assertEqual((z["status"],z["reason"]),("refused","policy_semantic_mismatch"))
        self.assertIsNone(z["value"])

    def test_positive_bidirectional_candidate_replays(self):
        z=solve("6/(x+1)=3/(x-1)",self.syntax,self.net,self.b,self.ar,identity_fast=True)
        self.assertEqual(z["status"],"unique")
        self.assertEqual(format_value(z["value"]),"3")
        self.assertTrue(z["forward_verified"])
        self.assertGreater(z["identity_skips"],0)

    def test_opt_in_quadratic_checks_two_fractional_roots(self):
        from vm_root_digit_policy import compile_policy,load_policy
        root=Path(__file__).resolve().parents[1]
        # Portable root weights are part of the experimental deliverable.
        ds,_=load_policy(root/"checkpoints/neural-root-digit-fit-v1-37-step300.npz")
        rules=compile_policy(ds)
        f=lambda rel:rules[rel].astype(bool)
        eq="x=(1/4)/x"
        default=solve(eq,self.syntax,self.net,self.b,self.ar)
        self.assertEqual(default["reason"],"quadratic_cross_elimination")
        self.assertNotIn("solutions",default)
        z=solve(eq,self.syntax,self.net,self.b,self.ar,quadratic=True,root_choose=f)
        self.assertEqual(z["status"],"two")
        self.assertEqual(set(format_value(k) for k in z["solutions"]),{"1/2","-1/2"})
        self.assertTrue(z["forward_verified"])

    def test_no_roots_distinct_from_nonrational_outside_scope(self):
        for e,k in (("x=(0-1)/x","none"),("x=2/x","refused"),("x=0/x","none")):
            z=solve(e,self.syntax,self.net,self.b,self.ar,quadratic=True,identity_fast=True)
            self.assertEqual(z["status"],k)
            self.assertEqual(z["solutions"],[])
        z=solve("x+1=0/x",self.syntax,self.net,self.b,self.ar,quadratic=True,identity_fast=True)
        self.assertEqual(z["status"],"unique")
        self.assertEqual(format_value(z["value"]),"-1")
        self.assertEqual(z["excluded_domains"],1)

    def test_wrong_root_digit_cannot_leak_a_root(self):
        z=solve("x=1/x",self.syntax,self.net,self.b,self.ar,quadratic=True,root_choose=lambda rel:rel==0)
        self.assertEqual(z["status"],"refused")
        self.assertEqual(z["reason"],"square_root_refusal")
        self.assertEqual(z["solutions"],[])
        self.assertIsNone(z["value"])
