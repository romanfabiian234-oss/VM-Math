"""Equal numeric results are not equivalent physical programs."""
import unittest

from neural_unit_program_contract import candidate_programs, evaluate, identity


def fixture():
    return dict(story="G1: 10 miles. G2: 10 miles. 2 hours. Loose integer 4.",
        candidates=[dict(id="old",start=4,end=12,value="10",unit="mile"),
                    dict(id="new",start=18,end=26,value="10",unit="mile"),
                    dict(id="duration",start=28,end=35,value="2",unit="hour"),
                    dict(id="unknown",start=51,end=52,value="4",unit=None)],
        program=dict(op="/",left_id="new",right_id="duration",unit="mile/hour"),answer="5")


class NeuralUnitPlanContractTest(unittest.TestCase):
    def test_equal_answer_does_not_hide_a_wrong_source(self):
        r=fixture(); p=r["program"]
        self.assertTrue(evaluate(r,p)["typed_plan"])
        z=evaluate(r,dict(p,left_id="old"))
        self.assertTrue(z["exact_answer"])
        self.assertFalse(z["typed_plan"])

    def test_rate_orientation_survives_and_missing_unit_is_visible(self):
        r=fixture(); p=r["program"]
        rev=dict(p,left_id=p["right_id"],right_id=p["left_id"],unit="hour/mile")
        self.assertNotEqual(identity(p),identity(rev))
        self.assertEqual(evaluate(r,rev)["runtime"]["answer"],"1/5")
        self.assertEqual(evaluate(r,dict(p,left_id="unknown"))["runtime"]["reason"],"missing_unit")
        self.assertIn(p,list(candidate_programs(r,["mile/hour"])))

    def test_commutative_identity_preserves_the_physical_pair(self):
        p=dict(op="+",left_id="old",right_id="new",unit="mile")
        self.assertEqual(identity(p),identity(dict(p,left_id="new",right_id="old")))
        self.assertNotEqual(identity(p),identity(dict(p,left_id="unknown",right_id="old")))
