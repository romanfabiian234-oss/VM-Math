"""A checked proposal subset is not a proof about untested legal assignments."""
from itertools import product
from pathlib import Path
import unittest
from unittest.mock import patch

from experimental_neural_masked_polynomial import solve_row,verify_masked_proposals


def row(skeleton,choices,*observations):
    return dict(skeleton=skeleton,choices=list(choices),
                observations=[dict(x=str(x),y=str(y)) for x,y in observations])


class ProposalScopeGuardTest(unittest.TestCase):
    def test_empty_scope_finishes_with_no_assignments_or_arithmetic(self):
        w=row("(x @0 2)","+*-",(3,5))
        with patch("experimental_neural_masked_polynomial.Arithmetic.dispatch",
                   side_effect=AssertionError("empty proposal scope used ALU")) as dispatch:
            out=verify_masked_proposals(w,None,None,[])
        self.assertFalse(dispatch.called)
        self.assertEqual((out["status"],out["checked_count"],out["matched_count"],out["answers"]),
                         ("checked",0,0,[]))
        self.assertEqual(out["proof"]["legal_assignment_count"],3)
        self.assertEqual(out["proof"]["assignments_checked"],0)
        self.assertEqual(out["proof"]["alu_calls"],0)
        self.assertEqual(out["proof"]["comparisons"],0)

    def test_rejects_illegal_duplicate_or_untyped_proposals_without_arithmetic(self):
        w=row("(x @0 2)","+*-",(3,5))
        for vectors,reason in (([["/"]],"masked_illegal_proposal"),
                               ([["+","-"]],"masked_illegal_proposal"),
                               (["+"],"masked_illegal_proposal"),
                               ([[1]],"masked_illegal_proposal"),
                               ([["+"],["+"]],"masked_duplicate_proposal"),
                               ((x for x in [["+"]]),"masked_invalid_proposals")):
            with self.subTest(reason=reason):
                o=verify_masked_proposals(w,None,None,vectors)
                self.assertEqual((o["status"],o["reason"],o["failure_stage"]),
                                 ("refused",reason,"proposals"))
                self.assertEqual((o["answers"],o["checked_count"],o["matched_count"]),([],0,0))
                self.assertEqual(o["proof"]["dispatch_calls"],0)


class LearnedProposalScopeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from audit_adaptive_rational_input import load_stack

        stack=Path(__file__).resolve().parents[1]/"checkpoints"
        _,cls.b,cls.ar,*_=load_stack(stack,37)

    def verify(self,w,m):
        return verify_masked_proposals(w,self.b,self.ar,m)

    def test_exact_counts_and_status_for_single_match_or_miss(self):
        w=row("(x @0 2)","+*-",(1,"6/2"),(3,5))
        for vectors,expected in (([["+"]],[["+"]]),([["*"]],[])):
            with self.subTest(vectors=vectors):
                z=self.verify(w,vectors)
                self.assertEqual((z["status"],z["checked_count"],z["matched_count"],z["answers"]),
                                 ("checked",1,len(expected),expected),z)
                self.assertEqual((z["proof"]["assignment_count"],z["proof"]["assignments_checked"],
                                  z["proof"]["legal_assignment_count"]),(1,1,3))

    def test_split_full_space_preserves_equal_polynomial_distinct_vectors(self):
        w=row("((x @0 2) @1 2)","+-*",(0,0),(1,1),(3,3))
        vectors=list(product(w["choices"],repeat=2))
        left=self.verify(w,vectors[:3])
        right=self.verify(w,vectors[3:])
        complete=solve_row(w,self.b,self.ar,method="exhaustive")
        self.assertEqual((left["status"],right["status"],complete["status"]),
                         ("checked","checked","ambiguous"))
        self.assertEqual((left["checked_count"],right["checked_count"]),(3,6))
        self.assertEqual([z["proof"]["legal_assignment_count"] for z in (left,right)],[9,9])
        self.assertEqual(left["answers"],[["+","-"]])
        self.assertEqual(right["answers"],[["-","+"]])
        self.assertEqual(left["answers"]+right["answers"],complete["answers"])
        self.assertEqual(self.verify(w,list(reversed(vectors)))["answers"],[["-","+"],["+","-"]])

    def test_late_overflow_must_not_publish_first_valid_proposal(self):
        w=row("(((30 * 30) * (30 * 30)) @0 (x + 30))","+*",(0,810030))
        safe=self.verify(w,[["+"]])
        self.assertEqual((safe["status"],safe["answers"]),("checked",[["+"]]))
        z=self.verify(w,[["+"],["*"]])
        self.assertEqual((z["status"],z["reason"],z["answers"],z["checked_count"],z["matched_count"]),
                         ("refused","overflow",[],0,0),z)
        self.assertEqual(z["proof"]["assignment_count"],2)
        self.assertGreater(z["proof"]["dispatch_calls"],0)
