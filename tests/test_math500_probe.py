from fractions import Fraction as Q
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from math500_probe import gold_value, load, proof_audit, route


class Math500ProbeTests(unittest.TestCase):
    def test_full_expression_conversion_only(self):
        self.assertEqual(route(r"Evaluate $\frac{1}{2}+2$.",True),(Q(5,2),"expression"))
        self.assertEqual(route(r"Translate $1+2$ into Spanish.",True),(None,None))
        self.assertEqual(route(r"Solve $4*x = 7$ for $x$.",True),(Q(7,4),"linear"))

    def test_unsupported_and_proof_tally(self):
        self.assertEqual(gold_value(r"-\frac{3}{4}"),Q(-3,4))
        self.assertIsNone(gold_value("x=7"))
        c=proof_audit(r"$1+2=3$, $1=2$, and $f(x)=10$.")
        self.assertEqual(dict(c),{"equations":3,"equal":1,"unequal":1,"unsupported":1})

    def test_rejects_arbitrary_edits_to_the_frozen_snapshot(self):
        with TemporaryDirectory() as d:
            p=Path(d)/"test.jsonl";p.write_text("{}\n")
            with self.assertRaises(ValueError):
                load(p)
