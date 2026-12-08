"""Checkpoint-free tests for legal conditional normalization and bounded execution."""

import math
from random import Random
import unittest

from audit_neural_hidden_rule_hierarchical import assess_hierarchical, joint_scores, rank_programs
from vm_hidden_rule_induction_data import development_rows
from vm_hidden_rule_program_data import execute


def tied():
    return dict(prediction=None,guard_scores=[0]*54,left_by_guard=[[0]*8 for _ in range(54)],
                right_by_guard=[[0]*8 for _ in range(54)],
                branch_log_normalizers=[math.log(56)]*54)


class HierarchicalAuditTest(unittest.TestCase):
    def test_heap_matches_independent_sorted_normalized_oracle(self):
        rng=Random(380955)
        x=tied()
        x["guard_scores"]=[rng.uniform(-2,2) for _ in range(54)]
        for k in ("left_by_guard","right_by_guard"):
            x[k]=[[rng.uniform(-3,3) for _ in range(8)] for g in range(54)]
        x["branch_log_normalizers"]=[]
        gold=[]
        for g, (left,right) in enumerate(zip(x["left_by_guard"],x["right_by_guard"],strict=True)):
            pairs=[(l,r,left[l]+right[r]) for l in range(8) for r in range(8) if l!=r]
            n=math.log(sum(math.exp(z) for _,_,z in pairs))
            x["branch_log_normalizers"].append(n)
            gold.extend((x["guard_scores"][g]+z-n,(g,l,r)) for l,r,z in pairs)
        gold.sort(key=lambda z:(-z[0],z[1]))
        self.assertEqual(rank_programs(x),[p for _,p in gold[:32]])
        products=list(joint_scores(x))
        self.assertEqual(len(products),3024)
        self.assertAlmostEqual(sum(math.exp(z) for _,z in products),1)
        x["branch_log_normalizers"][1]+=0.1
        with self.assertRaises(ValueError):
            rank_programs(x)

    def test_normalization_is_shift_invariant_and_ties_respect_factor_ids(self):
        x=tied()
        exact=rank_programs(x,4)
        self.assertEqual(exact,[(0,0,1),(0,0,2),(0,0,3),(0,0,4)])
        x["left_by_guard"][53]=[30]*8
        x["right_by_guard"][53]=[2]*8
        x["branch_log_normalizers"][53]+=32
        self.assertEqual(rank_programs(x,4),exact)

    def test_orthogonal_permutation_query_and_budget_metrics(self):
        rows=development_rows(37,4)
        calls=[]
        def scorer(public):
            calls.append(public)
            self.assertEqual(set(public),{"demos","query"})
            return tied()
        x=assess_hierarchical(rows,scorer,execute=execute,permute_demos=True,check_queries=True)
        self.assertEqual(len(calls),2*len(rows))
        self.assertEqual(x["offline_only"][32]["work"]["programs"],len(rows)*32)
        self.assertEqual(x["ranking_work"]["legal_joint_scores"],len(rows)*2*3024)
        self.assertEqual(x["permutation"]["top32_overlap"],len(rows)*32)
        q=x["query_invariance"]
        self.assertGreater(q["comparisons"],0)
        self.assertEqual(q["top32_overlap"],q["top32_positions"])


if __name__=="__main__":
    unittest.main()
