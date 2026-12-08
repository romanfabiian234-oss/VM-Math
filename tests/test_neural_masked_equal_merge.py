"""Byte-identical ALU lane coalescing must not coalesce logical witnesses."""
from pathlib import Path
import unittest

from experimental_neural_masked_polynomial import (
    _coalesce_operands,solve_row,verify_masked_proposals,
)
from experimental_neural_radical_interval import pack_bound


MERGE_KEYS={"alu_lanes_tried","alu_lanes_reused","alu_lane_batches_with_merges"}


def fixture(skeleton,choices,*pairs):
    return dict(skeleton=skeleton,choices=list(choices),
                observations=[dict(x=str(x),y=str(y)) for x,y in pairs])


class PhysicalOperandKeyTest(unittest.TestCase):
    def test_keeps_order_and_does_not_merge_equal_values_with_different_bytes(self):
        a,b,c,n=(pack_bound(s,24) for s in ("3","2","6/2","-3"))
        left,right,gather=_coalesce_operands((a,a,b,c,n),(b,b,a,b,b))
        self.assertEqual(gather,[0,0,1,2,3])
        for actual,want in zip(left,(a,b,c,n),strict=True):
            self.assertIs(actual,want)
        for actual,want in zip(right,(b,a,b,b),strict=True):
            self.assertIs(actual,want)

    def test_rejects_nonboolean_opt_in_before_using_backend(self):
        w=fixture("(x @0 2)","+*",(1,3))
        with self.assertRaises(ValueError):
            solve_row(w,None,None,merge_equal=1)


class LearnedMaskedEqualMergeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from audit_adaptive_rational_input import load_stack

        p=Path(__file__).resolve().parents[1]/"checkpoints"
        _,cls.b,cls.ar,*_=load_stack(p,37)

    def counts(self,z):
        p=z["proof"]
        self.assertEqual(p["alu_lanes_tried"],p["alu_calls"]+p["alu_lanes_reused"])
        self.assertGreater(p["alu_lanes_reused"],0)
        self.assertGreater(p["alu_lane_batches_with_merges"],0)

    def test_duplicate_observations_keep_distinct_witnesses_and_legacy_schema(self):
        w=fixture("((x @0 2) @1 2)","-+*",(1,1),(1,1),(3,3))
        default=solve_row(w,self.b,self.ar,packed_compare=True)
        explicit=solve_row(w,self.b,self.ar,packed_compare=True,merge_equal=False)
        wide=solve_row(w,self.b,self.ar,packed_compare=True,merge_equal=True)
        self.assertEqual(default,explicit)
        self.assertEqual(set(wide)-set(default),{"merge_equal"})
        self.assertEqual(set(wide["proof"])-set(default["proof"]),MERGE_KEYS)
        self.assertEqual((wide["status"],wide["answers"]),("ambiguous",[["-","+"],["+","-"]]))
        self.assertEqual(wide["answers"],default["answers"])
        self.assertEqual(wide["proof"]["assignments_checked"],9)
        self.assertEqual(wide["proof"]["observations"],3)
        self.assertEqual(wide["proof"]["alu_lanes_tried"],default["proof"]["alu_calls"])
        self.counts(wide)
        self.assertLess(wide["proof"]["alu_calls"],default["proof"]["alu_calls"])

    def test_over_limit_merged_lane_never_publishes_safe_candidate(self):
        text="(((30 * 30) * (30 * 30)) @0 (x + 30))"
        only=solve_row(fixture(text,"+",(0,810030),(0,810030)),self.b,self.ar,merge_equal=True)
        self.assertEqual((only["status"],only["answers"]),("unique",[["+"]]))
        bad=solve_row(fixture(text,"+*",(0,810030),(0,810030)),self.b,self.ar,merge_equal=True)
        self.assertEqual((bad["status"],bad["reason"],bad["answers"]),("refused","overflow",[]),bad)
        self.assertEqual(bad["proof"]["matched_assignments"],0)
        self.counts(bad)

    def test_subset_proposals_keep_legacy_lane_and_completion_scope(self):
        w=fixture("(x @0 2)","+*",(1,3),(1,3))
        whole=solve_row(w,self.b,self.ar,merge_equal=True)
        subset=verify_masked_proposals(w,self.b,self.ar,[["+"]])
        self.assertEqual((whole["status"],whole["answers"]),("unique",[["+"]]))
        self.assertEqual((subset["status"],subset["checked_count"],subset["matched_count"],subset["answers"]),
                         ("checked",1,1,[["+"]]))
        self.assertNotIn("merge_equal",subset)
        self.assertTrue(MERGE_KEYS.isdisjoint(subset["proof"]))
        self.assertEqual(subset["proof"]["legal_assignment_count"],2)
        self.assertEqual(subset["proof"]["alu_calls"],2,"both observation lanes still run in subset mode")
