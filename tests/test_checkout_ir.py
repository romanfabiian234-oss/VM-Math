from fractions import Fraction
import unittest

import numpy as np

from checkout_audit import CASES, scored, verify
from checkout_ir import ROLES, Sample, decode, execute, panels, parse


class CheckoutTests(unittest.TestCase):
    def test_all_positive_constructed_labels_match_independent_oracle(self):
        for split in (1,2):
            for sample in panels(split):
                if sample.gold is None:
                    continue
                fs,t=parse(sample.text)
                self.assertEqual(execute(fs,sample.roles,t),sample.gold,sample.text)

    def test_conflicting_and_invalid_units(self):
        for text in ("The order contains 3 units. Each unit costs €12. Find the final bill?",
                     "The order contains 3 units. Each unit costs $1,200. Find the final bill?",
                     "The order contains 3 units. Each unit costs $11. Find the profit?"):
            self.assertEqual(parse(text),((),None))
        fs,t=parse("The order contains 3 units. Each unit costs $11. Shipping is $4. Find the final bill?")
        self.assertEqual(execute(fs,("quantity","price","shipping"),t),Fraction(37))
        self.assertIsNone(execute(fs,("quantity","price","price"),t))
        self.assertIsNone(execute(fs,("price","quantity","shipping"),t))

    def test_types_can_rescue_a_learned_preference(self):
        fs,t=parse("The shopper buys 4 items. Every piece has a price of $15. A discount of 20% is applied. Find the final bill?")
        p=np.full((3,len(ROLES)),.01)
        p[:,ROLES.index("discount")]=.5
        for i,k in enumerate(("quantity","price","discount")):
            p[i,ROLES.index(k)]=.45 if i<2 else .5
        p/=p.sum(1,keepdims=True)
        self.assertIsNone(decode(fs,t,p,"greedy")[0])
        v,roles=decode(fs,t,p,"constrained")
        self.assertEqual(v,Fraction(48))
        self.assertTrue(verify(fs,roles))

    def test_verifier_rejects_optional_unbound_and_future_values(self):
        for clause,role in (("Shipping is not $4","shipping"),("A refund of $9 is optional","shipping"),
                            ("The future sales tax is 10%","tax"),("It weighs 7 ounces","quantity")):
            fs,t=parse("They order 3 items. Each unit costs $12. "+clause+". Find the final bill?")
            self.assertFalse(verify(fs,("quantity","price",role)))

    def test_hand_panel_has_only_exact_or_no_answer_under_guarded_rules(self):
        panel=[Sample(q,Fraction(a) if a else None,None,"manual-boundary") for q,a in CASES]
        r=scored(panel,None,False,0.,0.,"rules",True)
        self.assertGreaterEqual(r["exact"],5)
        self.assertEqual(r["wrong_supported"],0)
        self.assertEqual(r["false_accept"],0)


if __name__=="__main__":unittest.main()
