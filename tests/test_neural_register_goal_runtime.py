"""Small, independent checks for learned search boundaries and path provenance."""

import copy
from hashlib import sha256
import json
from pathlib import Path
import unittest
from unittest.mock import patch


def toy():
    return {"initial": [3, 2, 100, 0, 0, 0], "goal": [[4, 7]], "cap": 3,
            "menu": [["+", 5, 0, 2], ["+", 3, 0, 1], ["+", 4, 3, 1],
                     ["-", 3, 3, 3], ["+", 5, 2, 2]]}


def replay(initial, menu, goal, indices):
    """Independent offline validator; no use by search to choose its next edge."""
    current = list(initial)
    stop = len(menu)
    visited = {tuple(current)}
    if not indices or indices[-1] != stop or stop in indices[:-1]:
        return None
    for j in indices[:-1]:
        if type(j) is not int or not 0 <= j < stop:
            return None
        op, dest, a, b = menu[j]
        value = current[a] + current[b] if op == "+" else current[a] - current[b]
        if not -127 <= value <= 127 or value == current[dest]:
            return None
        current[dest] = value
        if tuple(current) in visited:
            return None
        visited.add(tuple(current))
    return current if all(current[reg] == v for reg, v in goal) else None


def offline_step(state, action):
    op, target, a, b = action
    val = state[a] + state[b] if op == "+" else state[a] - state[b]
    if not -127 <= val <= 127 or val == state[target]:
        return None
    return state[:target] + (val,) + state[target + 1:]


def policy(*indices):
    seq = iter(indices)

    def choose(_, state, menu, goal):
        out = [0] * (len(menu) + 1)
        out[next(seq)] = 10
        return out

    return choose


class NeuralRegisterGoalRuntimeTest(unittest.TestCase):
    def test_validate_rejects_invalid_candidate_and_goal_without_renumbering(self):
        from neural_register_goal_runtime import validate_row
        r = toy()
        before = copy.deepcopy(r)
        validate_row(r)
        self.assertEqual(r, before)
        validate_row({**r, "goal": [[3, 5], [4, 7], [5, 0]]})
        for i, value in ((0, "*"), (1, -1), (1, True), (1, 6), (2, -1), (3, 6)):
            bad = toy()
            bad["menu"][1][i] = value
            with self.subTest(index=i, value=value), self.assertRaises((ValueError, TypeError)):
                validate_row(bad)
        for name, value in (("initial", [128, 2, 100, 0, 0, 0]),
                            ("initial", [3, 2, -128, 0, 0, 0]),
                            ("initial", [3, False, 100, 0, 0, 0]),
                            ("cap", False), ("cap", 8),
                            ("goal", [[-1, 100]]), ("goal", [[4, 128]]),
                            ("goal", [[4, 7], [4, 6]]),
                            ("goal", [[2, 100], [3, 5], [4, 7], [5, 0]])):
            with self.subTest(name=name, value=value), self.assertRaises((ValueError, TypeError)):
                validate_row({**r, name: value})

    def test_sealed_held_witnesses_and_small_exhaustive_negative_controls(self):
        artifact = Path(__file__).parent / "fixtures" / "vm_register_goal_independent.json"
        raw = artifact.read_bytes()
        self.assertEqual(sha256(raw).hexdigest(),
                         "d7b7155c7c8053a79f60abc66681e0a72aef341c50f26c1f829e69bb6974f15d")
        rows = json.loads(raw)["rows"]
        self.assertEqual(len(rows), 52)
        for r in rows:
            st, menu, goal, cap = (r[k] for k in ("initial", "menu", "goal", "cap"))
            with self.subTest(row=r["id"]):
                if r["expected"] == "reachable":
                    self.assertLessEqual(len(r["witness"]), cap)
                    self.assertIsNotNone(replay(st, menu, goal, [*r["witness"], len(menu)]))
                else:
                    live = seen = {tuple(st)}
                    for _ in range(cap):
                        fresh = {n for x in live for a in menu
                                 if (n := offline_step(x, a)) is not None and n not in seen}
                        seen, live = seen | fresh, fresh
                    self.assertFalse(any(all(x[r] == v for r, v in goal) for x in seen))
                    self.assertEqual(len(seen), r["offline_states_through_cap"])

    def test_certified_stop_and_original_path_preserved(self):
        from neural_register_goal_runtime import search
        r = toy()
        with patch("neural_register_goal_runtime._adapter", return_value=offline_step):
            z = search(r, policy(1, 2, 5), None, None, None, beam_width=1,
                       expansion_cap=2, trace=True)
        self.assertEqual((z["status"], z["path"], z["final"]), ("solved", [1, 2], [3, 2, 100, 5, 7, 0]))
        self.assertEqual(z["expanded"], 2)

    def test_bad_stop_budget_and_false_intermediate_fail_atomically(self):
        from neural_register_goal_runtime import search
        r = toy()
        fake = lambda state, action: (*state[:4], 7, state[5])
        choices = ((policy(5), offline_step, 2), (policy(1, 2, 5), offline_step, 1),
                   (policy(1, 2, 0, 0), offline_step, 4), (policy(0, 5), fake, 2))
        for suggest, step, budget in choices:
            with patch("neural_register_goal_runtime._adapter", return_value=step):
                z = search(r, suggest, None, None, None, beam_width=1,
                           expansion_cap=budget, trace=True)
            self.assertEqual((z["status"], z["path"], z["final"], z["trace"]),
                             ("refused", [], None, []), z)
            self.assertLessEqual(z["expanded"], budget)

    def test_independent_replay_requires_stop_goal_original_index_and_bound(self):
        r = toy()
        ans = [3, 2, 100, 5, 7, 0]
        for path, expected in (([1, 2, 5], ans), ([1, 2], None), ([5], None), ([5, 1, 2], None),
                               ([2, 1, 5], None), ([4, 5], None), ([3, 1, 2, 5], None),
                               ([1, 3, 1, 2, 5], None)):
            with self.subTest(path=path):
                self.assertEqual(replay(r["initial"], r["menu"], r["goal"], path), expected)


if __name__ == "__main__":
    unittest.main()
