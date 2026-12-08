"""Checkpoint-free boundary tests for two-stage scoring."""

import unittest

from audit_neural_hidden_rule_two_stage import IndependentReference, assess_two_stage


def fixture():
    return [{"id":"tiny-a","parent":"tiny","demos":[[[0,0,0],1],[[0,0,1],1],
                                                     [[1,0,0],1],[[0,1,0],1]],
             "query":[-1,0,0],"status":"unique","answer":2,"family":"protocol"}]


def packet(mode, **changes):
    x=dict(status="unique",answer=2,candidates=[],diagnostics={
        "support_answers":[2], "outer_layouts":(["identity","flip","bump","lower"]
                                               if mode=="all" else ["identity"]),
        "full_program_expansions":0,"model_forward_calls_per_batch":2})
    x.update(changes)
    return x


class TwoStageAuditTest(unittest.TestCase):
    def test_same_exact_union_used_for_both_ablations_after_public_whitelist(self):
        calls=[]
        def scorer(q,*,mode):
            calls.append(q)
            self.assertEqual(set(q),{"demos","query"})
            return packet(mode)
        ref=IndependentReference(lambda d,q:(2,))
        a=assess_two_stage(fixture(),scorer,ref,mode="all")
        b=assess_two_stage(fixture(),scorer,ref,mode="identity")
        self.assertEqual(calls[0],calls[1])
        self.assertEqual(a["results"]["total"]["exact"],1)
        self.assertEqual(b["results"]["total"]["exact"],1)
        self.assertEqual(a["projection_support_diagnostic"]["native_outer_layouts"],4)
        self.assertEqual(b["projection_support_diagnostic"]["native_outer_layouts"],1)

    def test_missing_exact_union_branch_false_accept_is_not_hidden(self):
        rows=fixture();rows[0].update(status="ambiguous",answer=None)
        z=assess_two_stage(rows,lambda q,mode:packet(mode),
                           IndependentReference(lambda d,q:(2,3)),mode="identity")
        self.assertEqual(z["results"]["total"]["false_accept"],1)
        self.assertEqual(z["projection_support_diagnostic"]["missing"],1)

    def test_nonempty_full_program_inventory_refused(self):
        with self.assertRaises(ValueError):
            assess_two_stage(fixture(),lambda q,mode:packet(mode,candidates=[{}]),
                             IndependentReference(lambda d,q:(2,)),mode="all")


if __name__=="__main__":
    unittest.main()
