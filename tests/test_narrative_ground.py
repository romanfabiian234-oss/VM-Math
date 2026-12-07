import unittest
from fractions import Fraction as Q
from narrative_ground import source,strict,learn,learned_prob
from narrative_ground_probe import slot


class NarrativeGround(unittest.TestCase):
    def test_roles_and_units_change_total(self):
        base="Mira started with 2 dollars. Mira gave Tova 30 cents."
        self.assertEqual(strict(base,"What is the final amount for Mira in cents?"),170)
        self.assertEqual(strict(base.replace("Mira gave Tova","Tova gave Mira"),
                                "What is the final amount for Mira in cents?"),230)

    def test_unsupported_hypothetical_and_unknown_units(self):
        for mode in ("hypothetical","dual-anchor","unit-clash","missing-start"):
            p,q,v,_=slot(70255,mode)
            self.assertIsNone(strict(p,q))

    def test_quoted_cancel_and_independent_explicit_source_span(self):
        p,q,v,_=slot(70253,"quoted")
        self.assertEqual(strict(p,q),v)
        row=source("6 grams went from Mira to Tova","tova")
        self.assertEqual((row.role,row.quantity,row.amount_span),("add",Q(6),(0,1)))

    def test_learning_deterministic(self):
        data=[x for i in range(10) for x in slot(i,"same",True)[3]]
        self.assertEqual(learned_prob("Mira removed 3 grams","mira",learn(data,2)),
                         learned_prob("Mira removed 3 grams","mira",learn(data,2)))

    def test_decimal_does_not_split_measurement(self):
        t="Mira started with 2.10 dollars. Mira gave Tova 0.40 dollars."
        self.assertEqual(strict(t,"What is the final amount for Mira in cents?"),170)
        self.assertIsNone(strict(t.replace("0.40","0..40"),"What is the final amount for Mira in cents?"))
