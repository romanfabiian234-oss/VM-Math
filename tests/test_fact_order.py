from fractions import Fraction
import unittest

from audit_fact_order import audited_swap
from audit_fact_order_alignment import aligned


class FactOrderTest(unittest.TestCase):
    def test_checks_preserved_reference_grounding(self):
        row=dict(question="Jamie counts 18 buttons in a drawer. Morgan counts 12 buttons in a box. How many buttons are there in total?",
                 answer="Compute <<18+12=30>>.\n#### 30")
        s,n=audited_swap(row)
        self.assertEqual(n,1)
        self.assertEqual(s,"Morgan counts 12 buttons in a box. Jamie counts 18 buttons in a drawer. How many buttons are there in total?")

    def test_rejects_directional_pronouns_and_missing_counts(self):
        q="Jamie counts 18 buttons in a drawer. She then finds 12 buttons in a box. How many buttons are there in total?"
        with self.assertRaisesRegex(ValueError,"potential_temporal_or_referential_dependency"):
            audited_swap(dict(question=q,answer="Compute <<18+12=30>>.\n#### 30"))

    def test_aligned_pointer_order_is_allowed_only_when_commutative(self):
        x=[Fraction(18),Fraction(12)]
        self.assertEqual(aligned((0,0,1),x,x),aligned((0,0,1),x[::-1],x))
        self.assertNotEqual(aligned((1,0,1),x,x),aligned((1,0,1),x[::-1],x))
