from hashlib import sha256
from pathlib import Path
import json
import unittest

import numpy as np

from audit_adaptive_rational_input import load_stack
from experimental_neural_mobius import solve, _readable
from expression_eval import Unsupported
from learned_radical_field import RadicalField
from vm_inverse_policy import load_policy
from vm_math_affine_neural_expression import parser_for
from vm_neural_radical_oracle import verify_radical


class NeuralRadicalFieldTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=Path(__file__).resolve().parents[1]/"checkpoints"
        _,cls.backend,cls.routes,*_=load_stack(p,37)
        cls.net,_=load_policy(p/"neural-inverse-policy-local-verified-v1-37-step450.npz")
        cls.parser=parser_for(7)

    @staticmethod
    def packed(n,d=1):
        a,b=(np.array([int(z) for z in f"{v:024b}"],dtype=np.uint8) for v in (abs(n),d))
        return int(n<0),a,b

    def test_exact_division_and_conjugate_in_both_modes(self):
        for fast in (False,True):
            f=RadicalField(self.packed(2),self.backend,self.routes,fast=fast)
            r=(self.packed(1),self.packed(1));c=(self.packed(1),self.packed(-1))
            self.assertEqual(tuple(map(_readable,f.apply(2,r,c))),("-1","0"))
            self.assertEqual(tuple(map(_readable,f.apply(3,f.one,r))),("-1","1"))
            with self.assertRaisesRegex(Unsupported,"division_by_zero"):f.apply(3,r,f.zero)
            with self.assertRaisesRegex(Unsupported,"zero_denominator"):
                f.apply(3,r,(self.packed(1,0),self.packed(0)))

    def test_known_squares_do_not_enter_extension(self):
        for n in (0,-1,4):
            with self.assertRaises(Unsupported):
                RadicalField(self.packed(n),self.backend,self.routes)

    def test_old_refusal_and_two_exact_radicals_without_float(self):
        eq="x=2/x"
        a=solve(eq,self.parser,self.net,self.backend,self.routes,quadratic=True)
        self.assertEqual(a["reason"],"nonrational_discriminant")
        for fast in (False,True):
            r=solve(eq,self.parser,self.net,self.backend,self.routes,radical=True,radical_fast=fast)
            self.assertEqual(r["status"],"two_irrational")
            self.assertTrue(r["forward_verified"])
            v=[dict(p=_readable(p),q=_readable(q),d=_readable(r["discriminant"]))
               for p,q in r["radical_solutions"]]
            self.assertTrue(verify_radical(eq,v)["ok"])

    def test_wrong_selector_never_leaks_coefficients_as_solutions(self):
        r=solve("x=2/x",self.parser,self.net,self.backend,self.routes,radical=True,
                root_choose=lambda rel:rel==0)
        self.assertEqual(r["status"],"refused")
        self.assertEqual(r["radical_solutions"],[])
        self.assertFalse(r["forward_verified"])

    def test_predeclared_panel_matches_its_exact_labels(self):
        f=Path(__file__).resolve().parent/"fixtures/vm_neural_radical_blind.json"
        raw=f.read_bytes()
        self.assertEqual(sha256(raw).hexdigest(),"fae7f7de91a91d1951379b39e6e0c0022dbb06a14a2ec93ba6118163cb63d754")
        cases=json.loads(raw)
        positives=[x for x in cases if x["status"]=="two_irrational"]
        self.assertEqual(len(positives),16)
        self.assertTrue(all(verify_radical(x["equation"],x["answer"])["ok"] for x in positives))

    def test_conjugation_certifies_both_roots_and_keeps_original_divisions(self):
        e="x=3/(2+1/x)"
        b=solve(e,self.parser,self.net,self.backend,self.routes,
                radical=True,radical_fast=True,radical_conjugate=True)
        # This case may simplify to a rational result; use a truly
        # discriminant-nonsquare problem whose input still includes division.
        eq="x=3/(x+1)"
        z=solve(eq,self.parser,self.net,self.backend,self.routes,
                radical=True,radical_fast=True,radical_conjugate=True)
        self.assertIn(b["status"],("unique","two","two_irrational"))
        self.assertEqual(z["status"],"two_irrational")
        self.assertEqual(z["radical_proof"],dict(kind="exact_conjugation",
            explicit_roots=1,implied_roots=1,checked_divisions=1))
        v=[dict(p=_readable(p),q=_readable(q),d=_readable(z["discriminant"]))
           for p,q in z["radical_solutions"]]
        self.assertTrue(verify_radical(eq,v)["ok"])
