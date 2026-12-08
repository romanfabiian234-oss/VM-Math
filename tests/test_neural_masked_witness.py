"""Independent witness protocol tests; never conflate existence and uniqueness."""
from pathlib import Path
import unittest

from learned_masked_polynomial_witness import first_witness


def row(skeleton,choices,*points):
    return dict(skeleton=skeleton,choices=list(choices),
                observations=[dict(x=str(x),y=str(y)) for x,y in points])


class WitnessOrderGuardTest(unittest.TestCase):
    def test_bad_order_cannot_claim_no_witness_and_never_reaches_alu(self):
        fixture=row("(x @0 2)","+*-",(2,9))
        for proposed,reason in (
            ([["+"]],"witness_incomplete_order"),
            (["+","*","-"],"witness_invalid_vector"),
            ([["+","-"]],"witness_invalid_vector"),
            ([["+"],["/"],["-"]],"witness_illegal_vector"),
            ([["+"],["+"],["-"]],"witness_duplicate_vector"),
        ):
            with self.subTest(proposed=proposed):
                z=first_witness(fixture,None,None,proposed)
                self.assertEqual((z["status"],z["reason"],z["witness"],z["first_witness_rank"]),
                                 ("refused",reason,None,None),z)
                self.assertEqual(z["proof"]["dispatch_calls"],0)
                self.assertEqual(z["proof"]["branches_eliminated"],0)


class LearnedWitnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from audit_adaptive_rational_input import load_stack

        p=Path(__file__).resolve().parents[1]/"checkpoints"
        _,cls.b,cls.ar,*_=load_stack(p,37)

    def evaluate(self,fixture,order,**kwargs):
        return first_witness(fixture,self.b,self.ar,[[o] for o in order],**kwargs)

    def test_distinct_vectors_with_same_signature_are_verified_but_not_unique(self):
        fixture=row("(x @0 0)","+*-",(2,2),(4,4))
        for order in ("-+*","+-*"):
            with self.subTest(order=order):
                z=self.evaluate(fixture,order,batch_size=3)
                self.assertEqual((z["status"],z["witness"],z["first_witness_rank"]),
                                 ("witness",[order[0]],1),z)
                self.assertEqual(z["proof"]["fully_verified"],2)
                self.assertEqual(z["proof"]["branches_eliminated"],1)
                self.assertNotIn("answers",z)
                self.assertNotIn("unique",z)
                self.assertNotIn("ambiguous",z)

    def test_only_explicit_append_missing_authorizes_full_none_proof(self):
        fixture=row("(x @0 2)","+*-",(2,19))
        refuse=self.evaluate(fixture,"+",batch_size=1)
        self.assertEqual((refuse["status"],refuse["reason"],refuse["witness"]),
                         ("refused","witness_incomplete_order",None))
        z=self.evaluate(fixture,"+",batch_size=1,append_missing=True)
        self.assertEqual((z["status"],z["reason"],z["witness"]),("none",None,None),z)
        self.assertEqual((z["proof"]["assignment_count"],z["proof"]["appended_assignments"],
                          z["proof"]["branches_eliminated"],z["proof"]["branches_checked"]),(3,2,3,3))
        self.assertIsNone(z["first_witness_rank"])
        # Appending follows declared order (+,*,−); it does not sort operators.
        hit=self.evaluate(row("(x @0 2)","+*-",(3,6)),"+",batch_size=1,append_missing=True)
        self.assertEqual((hit["status"],hit["witness"],hit["first_witness_rank"]),
                         ("witness",["*"],2),hit)

    def test_exact_observation_elimination_and_fraction_equivalence(self):
        fixture=row("(x @0 2)","+*-",(0,2),(1,"6/2"))
        z=self.evaluate(fixture,"*+-",batch_size=3)
        self.assertEqual((z["status"],z["witness"],z["first_witness_rank"]),
                         ("witness",["+"],2),z)
        p=z["proof"]
        self.assertEqual((p["branches_eliminated"],p["fully_verified"],p["observations_checked"]),
                         (2,1,4))
        self.assertGreater(p["comparison_products"],0,"noncanonical observed fraction uses exact cross-products")

    def test_memo_is_scoped_to_each_task_and_input_observation(self):
        first=self.evaluate(row("(x @0 2)","+*",(3,5)),"+*",batch_size=2)
        other=self.evaluate(row("(x @0 2)","+*",(4,8)),"+*",batch_size=2)
        again=self.evaluate(row("(x @0 2)","+*",(3,5)),"+*",batch_size=2)
        self.assertEqual([x["witness"] for x in (first,other,again)],[["+"],["*"],["+"]])
        self.assertEqual([x["proof"]["alu_calls"] for x in (first,other,again)],[2,2,2])
        self.assertEqual([x["proof"]["memo_hits"] for x in (first,other,again)],[0,0,0])

    def test_reached_overflow_is_refusal_not_elimination(self):
        text="(((30 * 30) * (30 * 30)) @0 (x + 30))"
        z=self.evaluate(row(text,"+*",(0,0)),"+*",batch_size=1)
        self.assertEqual((z["status"],z["reason"],z["witness"]),
                         ("refused","overflow",None),z)
        self.assertEqual(z["proof"]["branches_checked"],1)
        self.assertEqual(z["proof"]["branches_eliminated"],1)
        self.assertIsNone(z["first_witness_rank"])
        # Existence permits a successful early return before the overflow;
        # that return is not a complete list or uniqueness claim.
        early=self.evaluate(row(text,"+*",(0,810030)),"+*",batch_size=1)
        self.assertEqual((early["status"],early["witness"],early["first_witness_rank"]),
                         ("witness",["+"],1),early)
        self.assertEqual(early["proof"]["branches_started"],1)
