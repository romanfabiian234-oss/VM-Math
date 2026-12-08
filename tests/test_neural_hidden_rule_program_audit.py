"""Checkpoint-free tests of bounded offline factorial diagnostics."""

import unittest

from audit_neural_hidden_rule_program import assess, offline_prefixes, rank_programs
from vm_hidden_rule_induction_data import development_rows
from vm_hidden_rule_program_data import execute, support


def flat():
    return {"prediction": None, "guard_scores": [0]*54, "left_scores": [0]*8,
            "right_scores": [0]*8}


class HiddenRuleProgramAuditTest(unittest.TestCase):
    def test_stable_ties_skip_equal_arms_and_strict_work_cap(self):
        self.assertEqual(rank_programs(flat(), 4),
                         [(0, 0, 1), (0, 0, 2), (0, 0, 3), (0, 0, 4)])
        with self.assertRaises(ValueError):
            rank_programs(flat(), 33)
        x = flat()
        x["right_scores"][0] = float("nan")
        with self.assertRaises(ValueError):
            rank_programs(x)

    def test_unanimous_subset_cannot_certify_an_ambiguous_episode(self):
        row = next(r for r in development_rows(37, 4) if r["status"] == "ambiguous")
        program = support(row["demos"])[0]
        x = flat()
        for k, i in zip(("guard_scores","left_scores","right_scores"), program, strict=True):
            x[k][i] = 50

        calls = []
        def scorer(public):
            self.assertEqual(set(public), {"demos", "query"})
            calls.append(public)
            return x

        y = assess([row], scorer, execute=execute, permute_demos=True)
        self.assertEqual(len(calls), 2)
        self.assertEqual(y["results"]["total"]["exact"], 1)
        prefix = y["offline_only"][1]
        self.assertEqual(prefix["work"]["supported"], 1)
        self.assertEqual(prefix["consensus"]["results"]["total"]["false_accept"], 1)
        self.assertEqual(y["details"][0]["offline_prefixes"][1]["consensus"],
                         execute(program, row["query"]))

    def test_counts_actual_demo_and_query_calls_not_full_board(self):
        case = {"demos": [[[-2, 0, 0], 7], [[0, 0, 0], 7]],
                "query": [1, 0, 0]}
        calls = []
        def mock_exec(p, x):
            calls.append((p, x))
            return 0
        y = offline_prefixes(case, flat(), mock_exec)
        self.assertEqual(len(calls), 32)
        self.assertEqual(y[32]["demo_evaluations"], 32)
        self.assertEqual(y[32]["query_evaluations"], 0)


if __name__ == "__main__":
    unittest.main()
