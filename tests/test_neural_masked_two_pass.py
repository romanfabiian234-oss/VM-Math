"""All-witness two-pass protocol tests, with a mocked exact subset verifier."""
from itertools import product
import unittest
from unittest.mock import call,patch

from learned_masked_polynomial_two_pass import complete_two_pass


VERIFY="learned_masked_polynomial_two_pass.verify_masked_proposals"


def row(skeleton,choices,*points):
    return dict(skeleton=skeleton,choices=list(choices),
                observations=[dict(x=str(x),y=str(y)) for x,y in points])


def receipt(scope,checked,answers,*,status="checked",reason=None,alu=0,legal=None):
    return dict(status=status,reason=reason,answers=[list(a) for a in answers],
                proof=dict(assignment_count=scope,assignments_checked=checked,
                           legal_assignment_count=scope if legal is None else legal,
                           alu_calls=alu))


class NeuralMaskedTwoPassTest(unittest.TestCase):
    def setUp(self):
        self.backend=object()
        self.routes=object()
        self.row=row("((x @0 2) @1 2)","+-*",(0,0),(1,1),(3,3))
        self.legal=list(product(self.row["choices"],repeat=2))
        self.ties=[("+","-"),("-","+")]
        self.keep=self.ties+[("*","*")]

    def solve(self,outputs,max_masks=5):
        with patch(VERIFY,side_effect=outputs) as verify:
            result=complete_two_pass(self.row,self.backend,self.routes,max_masks=max_masks)
        return result,verify.call_args_list

    def expect_call(self,vectors,observations,max_masks=5):
        return call(dict(self.row,observations=observations),self.backend,self.routes,vectors,max_masks=max_masks)

    def expect_refused(self,o,reason,stage):
        self.assertEqual((o["status"],o["reason"],o["failure_stage"],o["answers"]),
                         ("refused",reason,stage,[]),o)
        self.assertNotIn("full_proofs",o["proof"])
        self.assertNotIn("assignments_covered",o["proof"])

    def test_full_legal_space_first_and_only_survivors_later_with_distinct_ties(self):
        a=receipt(9,9,self.keep,alu=10,legal=9)
        b=receipt(3,3,self.ties,alu=4,legal=9)
        z,calls=self.solve([a,b],max_masks=4)
        self.assertEqual(calls,[self.expect_call(self.legal,self.row["observations"][:1],4),
                                self.expect_call(self.keep,self.row["observations"][1:],4)])
        self.assertEqual((z["status"],z["reason"],z["answers"]),
                         ("ambiguous",None,[["+","-"],["-","+"]]))
        p=z["proof"]
        self.assertEqual(p["legal_assignment_count"],9,"declared legal width is not summed across passes")
        self.assertEqual((p["assignments_covered"],p["retained_after_first"],p["full_proofs"],
                          p["eliminated_first"],p["eliminated_later"],p["alu_calls"]),(9,3,2,6,1,14))
        self.assertEqual([(x["expected_proposals"],x["checked"],x["observations"]) for x in p["passes"]],
                         [(9,9,1),(3,3,2)])

    def test_exact_empty_first_pass_preserves_none_without_running_tail(self):
        self.row["observations"][0]=dict(x="0",y="19")
        first=receipt(9,9,[],alu=8)
        z,calls=self.solve([first])
        self.assertEqual(calls,[self.expect_call(self.legal,self.row["observations"][:1])])
        self.assertEqual((z["status"],z["answers"],z["proof"]["full_proofs"]),("none",[],0))
        self.assertEqual((z["proof"]["eliminated_first"],z["proof"]["eliminated_later"]),(9,0))

    def test_single_observation_is_complete_immediately(self):
        self.row["observations"]=[dict(x="3",y="7")]
        survivor=[("+","+")]
        z,calls=self.solve([receipt(9,9,survivor,alu=8)])
        self.assertEqual(calls,[self.expect_call(self.legal,self.row["observations"])])
        self.assertEqual((z["status"],z["answers"],z["proof"]["assignments_covered"],
                          z["proof"]["full_proofs"]),("unique",[["+","+"]],9,1))

    def test_late_refusal_or_incomplete_receipt_cannot_publish_first_match(self):
        for late,reason in (
            (receipt(3,2,self.ties,status="refused",reason="overflow",legal=9),"overflow"),
            (receipt(3,2,self.ties,legal=9),"two_pass_incomplete_partition"),
            (receipt(3,3,[self.keep[0],self.keep[0]],legal=9),"two_pass_lost_branch_provenance"),
            (receipt(3,3,[("+","+")],legal=9),"two_pass_lost_branch_provenance"),
        ):
            with self.subTest(reason=reason):
                z,calls=self.solve([receipt(9,9,self.keep,legal=9),late])
                self.assertEqual(len(calls),2)
                self.expect_refused(z,reason,"remaining_observations")

    def test_partial_first_pass_cannot_prove_no_solution(self):
        z,calls=self.solve([receipt(9,8,[])])
        self.assertEqual(len(calls),1)
        self.expect_refused(z,"two_pass_incomplete_partition","first_observation")
