"""No-checkpoint tests of the counted successor observer and STOP certificate."""

import unittest
from unittest.mock import patch


def toy():
    return {"initial": [5, 3, 100, 0, 0, 0],
            "menu": [["+", 3, 2, 2], ["+", 4, 0, 1], ["-", 5, 0, 1]],
            "goal": [[4, 8]], "cap": 1}


def offline_step(state, action):
    op, d, l, r = action
    v = state[l] + state[r] if op == "+" else state[l] - state[r]
    if abs(v) > 127 or v == state[d]:
        return None
    return (*state[:d], v, *state[d+1:])


class NeuralRegisterGoalSuccessorRuntimeTest(unittest.TestCase):
    def run_stub(self, chooser, budget, apply=None):
        from neural_register_goal_successor_runtime import search_successors
        calls = []
        scores = []

        def logged(s, a):
            calls.append((s, a))
            return (apply or offline_step)(s, a)

        def scorer(_, state, menu, goal, outcomes):
            scores.append((state, menu, goal, tuple(outcomes), len(calls)))
            return chooser(state)

        with patch("neural_register_goal_successor_runtime._adapter", return_value=logged):
            z = search_successors(toy(), scorer, None, None, None, beam_width=1,
                                  expansion_cap=budget, trace=True)
        self.assertEqual(z["expanded"], len(calls))
        return z, calls, scores

    def test_budgeted_outcomes_omit_overflow_and_untried_keep_original_slots(self):
        # Index 0 overflows despite highest raw logit; index 2 is not tried.
        # Index 1 remains index 1, and STOP can execute at exact budget edge.
        z, calls, scores = self.run_stub(lambda s: [20, 4, 19, -1] if s[4] == 0
                                        else [20, 4, 19, 0], budget=2)
        first, last = scores
        self.assertEqual(first[3:], ((None, (5, 3, 100, 0, 8, 0), None), 2))
        self.assertEqual(last[3:], ((None, None, None), 2))
        self.assertEqual([a for _, a in calls], [tuple(x) for x in toy()["menu"][:2]])
        self.assertEqual((z["status"], z["path"], z["final"], z["scored"]),
                         ("solved", [1], [5, 3, 100, 0, 8, 0], 3))

    def test_negative_stop_is_not_forced_when_goal_and_budget_reached(self):
        z, _, scores = self.run_stub(lambda s: [0, 9, 0, -1e-8], budget=2)
        self.assertEqual(scores[-1][0][4], 8)
        self.assertEqual(scores[-1][3], (None, None, None))
        self.assertEqual((z["status"], z["path"], z["final"], z["trace"]),
                         ("refused", [], None, []))

    def test_high_stop_on_forged_alu_successor_fails_replay(self):
        def forged(s, a):
            # Contradicts signed bound and destination of actual index zero.
            return (s[0], s[1], s[2], s[3], 8, s[5])

        z, calls, scores = self.run_stub(lambda s: [8, 1, 0, -1] if s[4] == 0
                                        else [8, 1, 0, 9], budget=1, apply=forged)
        self.assertEqual(len(calls), 1)
        self.assertEqual(scores[-1][0][4], 8)
        self.assertEqual((z["status"], z["path"], z["final"], z["trace"]),
                         ("refused", [], None, []))


if __name__ == "__main__":
    unittest.main()
