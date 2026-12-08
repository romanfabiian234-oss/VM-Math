"""No-checkpoint tests for the matched projection/atom audit."""

import unittest

from audit_neural_hidden_rule_atom_projection import assess_projection
from vm_hidden_rule_induction_data import development_rows


def projected(public,*,k):
    return {"status":"ambiguous","answer":None,"candidates":[],
            "diagnostics":{"full_program_expansions":0,"support_class_ids":list(range(15)),
                           "support_answers":list(range(-7,8)),"support_class_count":15,
                           "candidate_pair_score_upper_bound":0,"top_k":None,"fit_candidates":None,
                           "demo_atom_match_checks":len(public["demos"])*54*8}}


class AtomProjectionAuditTest(unittest.TestCase):
    def test_work_and_projected_sets_are_diagnostic_not_predictions(self):
        rows=development_rows(37,4)
        def spy(r,*,k):
            self.assertEqual(set(r),{"demos","query"})
            return projected(r,k=k)
        v=assess_projection(rows,spy)
        self.assertEqual(v["work_totals"]["full_program_expansions"],0)
        self.assertEqual(v["work_totals"]["demo_atom_match_checks"],
                         sum(len(r["demos"])*54*8 for r in rows))
        self.assertEqual(v["results"]["total"]["accepted"],0)
        self.assertEqual(v["projection_diagnostic"]["contains_true_set"],len(rows))
        self.assertEqual(v["projection_diagnostic"]["omitted_true_values"],0)
        self.assertGreater(v["projection_diagnostic"]["extra_values"],0)

    def test_projection_rejects_enumeration_and_forged_support(self):
        rows=development_rows(37,4)
        for spoof in ("expansion","count","accepted","class"):
            def fake(row,*,k):
                r=projected(row,k=k)
                if spoof=="expansion":r["diagnostics"]["candidate_pair_score_upper_bound"]=1
                if spoof=="count":r["diagnostics"]["demo_atom_match_checks"]=0
                if spoof=="class":r["diagnostics"]["support_class_ids"][0]=-1
                if spoof=="accepted":r.update(status="unique",answer=0)
                return r
            with self.subTest(spoof=spoof),self.assertRaises(ValueError):
                assess_projection(rows,fake)

    def test_ranked_comparator_counts_its_candidates_without_projection_claim(self):
        rows=development_rows(83,4)
        def fake(row,*,k):
            return {"status":"ambiguous","answer":None,
                    "candidates":[{"guard":1,"true_arm":2,"false_arm":3}],
                    "diagnostics":{"full_program_expansions":1}}
        z=assess_projection(rows,fake,rule_mode="ranked")
        self.assertEqual(z["work_totals"]["full_program_expansions"],len(rows))
        self.assertEqual(z["projection_diagnostic"],{})
        self.assertEqual(z["results"]["total"]["accepted"],0)


if __name__=="__main__":
    unittest.main()
