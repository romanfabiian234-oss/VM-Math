from fractions import Fraction
import unittest

from grounded_rates import adversarials, panel, verified


BODY = ("Rowan began with 950 ml.\nRowan must reach 2 l.\n"
        "Rowan gains 30 ml/min.\nRowan operated for 0.5 h.\n")
DISTRACTOR = ("Linden began with 500 ml.\nLinden must reach 4 l.\n"
              "Linden gains 20 ml/min.\nLinden operated for 0.25 h.\n")


class GroundedRatesTests(unittest.TestCase):
    def test_recorded_literal_provenance_and_exact_output_units(self):
        got=verified(DISTRACTOR+BODY+"How much remains for Rowan? Reply in ml.","left")
        self.assertEqual(Fraction(got["value"]),150)
        self.assertEqual(got["sources"]["start"]["line"],5)
        self.assertEqual(got["sources"]["run"]["literal"],"0.5 h")
        got=verified(BODY+"How much longer must Rowan run? Reply in h.","time")
        self.assertEqual(Fraction(got["value"]),Fraction(1,12))

    def test_altered_question_changes_answer_not_sources(self):
        gain=verified(BODY+"What amount did Rowan gain? Reply in ml.","gain")
        current=verified(BODY+"What is the total for Rowan now? Reply in ml.","current")
        self.assertEqual(gain["sources"],current["sources"])
        self.assertEqual((gain["value"],current["value"]),("900","1850"))

    def test_incompatible_units_and_cross_subject_operands_rejected(self):
        end="How much is left for Rowan? Reply in ml."
        for bad in (BODY.replace("950 ml","950 cm"),BODY.replace("Rowan operated","Linden operated")+DISTRACTOR,
                    BODY.replace("2 l","1 l"),BODY.replace("30 ml","0 ml"),BODY.replace("0.5 h","0.2 m"),
                    BODY+"Rowan gains 3 ml/min.\n",BODY+"Rowan may have stopped.\n"):
            self.assertIsNone(verified(bad+end,"left"))
        self.assertIsNone(verified(BODY+DISTRACTOR+"How much is left for Rowan and Linden? Reply in ml.","left"))

    def test_unsupported_generated_forms_are_rejected_even_with_gold_target(self):
        neg=adversarials(panel("test"))
        self.assertEqual(len(neg),36)
        self.assertTrue(all(verified(c.text,c.target) is None for c in neg))
