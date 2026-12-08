"""No-checkpoint tests of atom audit boundaries and matched ablations."""

import unittest

from audit_neural_hidden_rule_atoms import assess_atoms, checked_proposal, rotation
from vm_hidden_rule_induction_data import development_rows


class AtomAuditTest(unittest.TestCase):
    def test_predictions_receive_only_public_fields_and_refusal_count_is_real(self):
        rows=development_rows(37,4)
        calls=[]
        def scorer(public,*,k):
            calls.append(public)
            self.assertEqual(set(public),{"demos","query"})
            self.assertEqual(k,32)
            return {"status":"ambiguous","answer":None,"candidates":[]}
        r=assess_atoms(rows,scorer)
        self.assertEqual(len(calls),8)
        self.assertEqual(r["results"]["total"]["actual_proposals"],0)
        self.assertEqual(r["results"]["total"]["accepted"],0)
        self.assertEqual(r["results"]["total"]["exact"],2)
        self.assertEqual(r["complete_supported_pairs"],0)
        self.assertTrue(all(z["predict_wall_seconds"]>=0 for z in r["details"]))

    def test_matched_ablation_moves_only_demo_answers_no_copy_is_scoring_only(self):
        rows=development_rows(83,8)
        def test_rows(mode):
            observations=[]
            def scorer(public,*,k):
                observations.append(public)
                return {"status":"unique","answer":0,
                        "candidates":[{"guard":0,"true_arm":0,"false_arm":1}]}
            return assess_atoms(rows,scorer,mode=mode),observations
        base,x=test_rows("model")
        moved,y=test_rows("permuted")
        for a,b in zip(x,y,strict=True):
            self.assertEqual(a["query"],b["query"])
            self.assertEqual(rotation(a["demos"]),b["demos"])
        self.assertEqual(base["complete_pairs"],moved["complete_pairs"])
        self.assertEqual(base["no_copy_pairs"],moved["no_copy_pairs"])
        self.assertEqual(base["results"]["no_copy_possible"],moved["results"]["no_copy_possible"])
        self.assertGreater(moved["permutation"]["permutation_changed"],0)
        self.assertGreater(moved["permutation"]["original_answer_or_status_changed"],0)

    def test_invalid_proposal_ids_partial_refusals_and_false_proof_are_rejected(self):
        p={"status":"ambiguous","answer":None,"candidates":[{"guard":1,"true_arm":0,"false_arm":2}]}
        for bad,k in (({**p,"answer":1},32),({**p,"diagnostics":{"certificate":True}},32),
                      ({**p,"diagnostics":{"full_program_expansions":0}},32),
                      ({**p,"candidates":p["candidates"]*2},32),
                      ({**p,"candidates":p["candidates"]*2},1)):
            with self.subTest(row=bad,k=k),self.assertRaises(ValueError):
                checked_proposal(bad,k)


if __name__=="__main__":
    unittest.main()
