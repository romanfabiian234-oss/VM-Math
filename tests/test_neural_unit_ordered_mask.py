"""Independent dimensional eligibility regressions (no model or checkpoint)."""

import unittest
from unittest.mock import patch

from audit_neural_unit_program_benchmark import compare_prediction
from neural_unit_program_contract import identity
from train_neural_unit_ordered_linker import typed_programs


def program(op, a, b, unit):
    return {"op": op, "left_id": a, "right_id": b, "unit": unit}


def row():
    story = ("The yellow cart covered 12 miles; the gray cart also covered 12 miles. "
             "The trip took 30 minutes. The waiting time was 0 minutes. The gauge read 8.")
    quantities = (("yellow", "12 miles", "mile", "12"), ("gray", "12 miles", "mile", "12"),
                  ("trip", "30 minutes", "minute", "30"), ("waiting", "0 minutes", "minute", "0"),
                  ("gauge", "8", None, "8"))
    inventory = []
    cursor = 0
    for key, text, unit, value in quantities:
        pos = story.index(text, cursor)
        inventory.append({"id": key, "start": pos, "end": pos + len(text),
                          "value": value, "unit": unit})
        cursor = pos + len(text)
    return {"story": story, "query": "How many miles per hour did the yellow cart average?",
            "candidates": inventory}


class NeuralUnitOrderedMaskTest(unittest.TestCase):
    @staticmethod
    def inventory(public):
        plans = typed_programs(public)
        return {identity(p) for p in plans}

    def test_unitless_operands_and_incompatible_dimensions_do_not_rank(self):
        plans = self.inventory(row())
        self.assertTrue(plans)
        self.assertTrue(all("gauge" not in p[1:3] for p in plans))
        self.assertNotIn(identity(program("+", "yellow", "trip", "mile")), plans)
        self.assertNotIn(identity(program("/", "yellow", "trip", "hour/mile")), plans)
        self.assertIn(identity(program("/", "yellow", "trip", "mile/hour")), plans)
        self.assertIn(identity(program("/", "trip", "yellow", "hour/mile")), plans)
        self.assertIn(identity(program("+", "yellow", "gray", "mile")), plans)

    def test_zero_only_masks_when_it_is_a_divisor(self):
        plans = self.inventory(row())
        self.assertFalse(any(p[0] == "/" and p[2] == "waiting" for p in plans))
        self.assertIn(identity(program("/", "waiting", "yellow", "hour/mile")), plans)
        self.assertIn(identity(program("+", "trip", "waiting", "minute")), plans)

    def test_physically_wrong_alias_survives_dimension_mask_but_is_not_full(self):
        raw = row()
        correct = program("/", "yellow", "trip", "mile/hour")
        alias = program("/", "gray", "trip", "mile/hour")
        # The static mask cannot resolve same-dimensional provenance. Both
        # choices are legal, but only one comes from the queried cart.
        self.assertIn(identity(correct), self.inventory(raw))
        self.assertIn(identity(alias), self.inventory(raw))
        key = {"program": correct, "answer": "24"}
        good = compare_prediction(raw, key, correct)
        bad = compare_prediction(raw, key, alias)
        self.assertTrue(good["full"], good)
        self.assertTrue(bad["exact_answer"] and bad["changed_source"], bad)
        self.assertFalse(bad["typed_plan"] or bad["full"], bad)

    def test_candidate_mask_does_not_consult_labels_or_execute(self):
        raw = row()
        with patch("neural_unit_program_contract.execute_candidate", side_effect=AssertionError("ran executor")):
            a = self.inventory(raw)
            b = self.inventory({**raw, "program": None, "answer": "12345", "family": "leak"})
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
