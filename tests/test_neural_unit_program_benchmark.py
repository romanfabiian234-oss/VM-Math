"""Independent held-runner boundary tests; no model or checkpoint required."""

import unittest

from audit_neural_unit_program_benchmark import compare_prediction, evaluate_panel, seal_row


def plan(op, left, right, unit):
    return {"op": op, "left_id": left, "right_id": right, "unit": unit}


def fixture():
    story = "Mara logged 12 dollars; Leo logged 12 dollars. Their pool had 7 dollars and 3 miles of route."
    a, b = story.index("12"), story.rindex("12")
    return {
        "id": "tiny-a", "parent": "tiny",
        "story": story,
        "query": "What is Mara's amount plus the pool money, in dollars?",
        "family": "test-only", "status": "supported", "known_answer": "19",
        "program": plan("+", "mara", "pool", "dollar"),
        "candidates": [
            {"id": "mara", "start": a, "end": a + 2, "value": "12", "unit": "dollar", "goal": True},
            {"id": "leo", "start": b, "end": b + 2, "value": "12", "unit": "dollar", "rank_gold": 0},
            {"id": "pool", "start": story.index("7"), "end": story.index("7") + 1,
             "value": "7", "unit": "dollar"},
            {"id": "route", "start": story.index("3"), "end": story.index("3") + 1,
             "value": "3", "unit": "mile"},
        ],
    }


class NeuralUnitProgramBenchmarkTest(unittest.TestCase):
    def test_public_entry_and_nested_candidates_are_allowlisted(self):
        source = fixture()
        sealed = seal_row(source)
        self.assertEqual(set(sealed), {"story", "query", "candidates"})
        self.assertEqual(sealed["story"], source["story"])
        self.assertEqual(sealed["query"], source["query"])
        self.assertEqual([c["id"] for c in sealed["candidates"]], ["mara", "leo", "pool", "route"])
        for candidate in sealed["candidates"]:
            self.assertEqual(set(candidate), {"id", "start", "end", "value", "unit"})
        self.assertIn("goal", source["candidates"][0], "sealing must not mutate source metadata")

    def test_live_scorer_receives_no_gold_or_family(self):
        source = fixture()
        supported = {"id": "tiny-a", "parent": "tiny", "family": "money",
                     "program": plan("+", "mara", "pool", "dollar"), "answer": "19"}
        calls = []

        def scorer(received):
            calls.append(received)
            self.assertEqual(received, seal_row(source))
            self.assertNotIn("family", received)
            return {"prediction": None}

        for gold in (supported, {**supported, "program": None, "answer": None}):
            evaluate_panel([source], [gold], scorer)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0], calls[1], "changing gold cannot change scorer input")

    def test_same_numeric_answer_from_wrong_source_is_not_a_full_hit(self):
        public = seal_row(fixture())
        goal = {"program": plan("+", "mara", "pool", "dollar"), "answer": "19"}
        good = compare_prediction(public, goal, plan("+", "pool", "mara", "dollar"))
        self.assertTrue(good["typed_plan"] and good["exact_answer"] and good["full"], good)
        self.assertFalse(good["changed_source"], good)
        alias = compare_prediction(public, goal, plan("+", "leo", "pool", "dollar"))
        self.assertTrue(alias["exact_answer"], alias)
        self.assertTrue(alias["changed_source"], alias)
        self.assertFalse(alias["typed_plan"] or alias["full"], alias)

    def test_numeric_answer_alone_cannot_hide_wrong_target_unit(self):
        raw = fixture()
        raw["story"] = "Unused route 12 miles and courier road 7 miles; reserve 12 dollars and donation 7 dollars."
        raw["query"] = "How many miles are in the route and road combined?"
        slots = []
        for oid, quote, value, unit in (
            ("route", "12 miles", "12", "mile"), ("road", "7 miles", "7", "mile"),
            ("reserve", "12 dollars", "12", "dollar"), ("donation", "7 dollars", "7", "dollar")
        ):
            i = raw["story"].index(quote)
            slots.append({"id": oid, "start": i, "end": i + len(value), "value": value, "unit": unit})
        raw["candidates"] = slots
        result = compare_prediction(seal_row(raw), {"program": plan("+", "route", "road", "mile"),
                                                   "answer": "19"},
                                    plan("+", "reserve", "donation", "dollar"))
        self.assertEqual(result["runtime"]["answer"], "19")
        self.assertFalse(result["exact_answer"] or result["typed_plan"] or result["full"], result)

    def test_unsupported_is_correct_only_with_explicit_abstention(self):
        public = seal_row(fixture())
        gold = {"program": None, "answer": None}
        good = compare_prediction(public, gold, None)
        self.assertTrue(good["full"], good)
        self.assertFalse(good["false_accept"] or good["unsafe_attempt"], good)
        for prediction, false_accept in (
            (plan("+", "mara", "pool", "dollar"), True),
            (plan("+", "mara", "route", "dollar"), False),
        ):
            with self.subTest(prediction=prediction):
                bad = compare_prediction(public, gold, prediction)
                self.assertFalse(bad["full"], bad)
                self.assertTrue(bad["unsafe_attempt"], bad)
                self.assertIs(bad["false_accept"], false_accept, bad)

    def test_forged_value_or_partial_digit_span_is_rejected(self):
        for update in ({"value": "21"}, {"end": None, "value": "1"}):
            raw = fixture()
            span = raw["candidates"][0]
            fix = {k: v if v is not None else span["start"] + 1 for k, v in update.items()}
            span.update(fix)
            with self.subTest(update=update), self.assertRaises(ValueError):
                seal_row(raw)


if __name__ == "__main__":
    unittest.main()
