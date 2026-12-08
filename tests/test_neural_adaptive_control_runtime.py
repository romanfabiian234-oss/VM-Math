"""No-checkpoint independent checks of bounded adaptive-control contracts."""

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np



FIXTURE = Path(__file__).parent / "fixtures" / "vm_adaptive_control_independent.json"
SEALED = "6232bd6522fb51c7429670eb22fa2a3a5d0eb8f41935eed2e84e66f29f1a5c8f"


def toy():
    return {"width": 6, "registers": [-1, 2, 0, 0, 0, 0], "entry": 0,
            "program": [{"address": 0, "op": "branch", "left": 0, "right": 1,
                         "kind": "lt", "yes": 1, "no": 2},
                        {"address": 1, "op": "add", "left": 0, "right": 1, "dst": 2, "next": 2},
                        {"address": 2, "op": "halt"}]}


def exact_reference(row, cap=128):
    """Independent integer reference, never used to choose learned routes."""
    regs = list(row["registers"])
    nodes = {z["address"]: z for z in row["program"]}
    addr = row["entry"]
    complete = []
    limit = 1 << (row["width"] - 1)
    for _ in range(cap):
        ins = nodes[addr]
        op = ins["op"]
        prior = regs.copy()
        jump = None
        decision = None
        if op != "halt":
            x, y = (regs[ins[k]] for k in ("left", "right"))
            if op == "branch":
                pred = ins["kind"]
                decision = (x < y if pred == "lt" else x <= y if pred == "le" else x == y)
                jump = ins["yes"] if decision else ins["no"]
            else:
                assert op in {"add", "sub"}
                result = x + y if op == "add" else x - y
                if not -limit <= result < limit:
                    return "refused", None, complete
                regs[ins["dst"]] = result
                jump = ins["next"]
        complete.append(dict(address=addr, op=op, before=prior, after=regs.copy(),
                             next=jump, branch=decision))
        if op == "halt":
            return "halted", regs, complete
        addr = jump
    return "refused", None, complete


class NeuralAdaptiveControlRuntimeTest(unittest.TestCase):
    def test_malformed_sealed_graph_never_runs(self):
        from neural_adaptive_control_runtime import validate_program
        self.assertEqual(validate_program(toy())[1:3], (6, 0))
        bad = []
        for key, value in (("width", 5), ("width", 17), ("width", True),
                           ("entry", True), ("registers", [-33, 0, 0, 0, 0, 0]),
                           ("registers", [0, 32, 0, 0, 0, 0]),
                           ("registers", [False, 0, 0, 0, 0, 0])):
            bad.append((f"{key}: {value}", {**toy(), key: value}))
        for k, value in (("yes", 1000), ("yes", True), ("yes", 2), ("left", -1),
                         ("kind", "always"), ("address", 1), ("answer", True)):
            r = toy()
            r["program"][0][k] = value
            bad.append((f"node {k}: {value}", r))
        r = toy()
        r["program"].pop()
        bad.append(("missing halt", r))
        r = toy()
        r["program"].append({"address": 3, "op": "halt"})
        bad.append(("two halts", r))
        for note, r in bad:
            with self.subTest(note=note), self.assertRaises((ValueError, TypeError)):
                validate_program(r)

    def test_independent_reference_replays_full_raw_fixture(self):
        raw = FIXTURE.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), SEALED)
        rows = json.loads(raw)["rows"]
        self.assertEqual(len({r["id"] for r in rows}), len(rows))
        self.assertGreaterEqual(len(rows), 12)
        for r in rows:
            with self.subTest(row=r["id"]):
                self.assertEqual(exact_reference(r), (r["status"], r["final"], r["trace"]))

    def test_bad_branch_and_integer_proposal_refuse_no_partial_registers(self):
        from neural_adaptive_control_runtime import rollout
        table = SimpleNamespace(cmp=np.array([
            [[0, 0], [0, 0]], [[1, 0], [2, 1]], [[2, 2], [2, 2]]
        ], dtype=np.uint8))
        for choice, reason in ((False, "unverified_neural_branch"),
                               (1, "invalid neural branch proposal")):
            with self.subTest(choice=choice), patch("neural_adaptive_control_runtime.Arithmetic") as ar:
                ar.return_value.calls = 0
                r = toy()
                snap = copy.deepcopy(r)
                z = rollout(r, (table,), None, None, lambda *_: choice, trace=False)
                self.assertEqual((z["status"], z["reason"], z["registers"], z["trace"]),
                                 ("refused", reason, None, []))
                ar.return_value.dispatch.assert_not_called()
                self.assertEqual(r, snap)


if __name__ == "__main__":
    unittest.main()
