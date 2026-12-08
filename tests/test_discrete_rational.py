import json
from pathlib import Path
import unittest
from unittest.mock import patch

from experimental_rational import demo

ROOT=Path(__file__).resolve().parents[1]
STACK=[ROOT/"checkpoints"/file for file in (
    "neural-gcd-discrete-v1-37-step600.npz",
    "neural-division-fraction-v1-37-step350.npz",
    "neural-rational-algebra-v1-37-step360.npz",
)]


class RationalBitsTest(unittest.TestCase):
    def test_run_without_oracles_signed_and_zero_denominator(self):
        deny=AssertionError("offline only")
        with patch("train_discrete_rational.Fraction",side_effect=deny), \
             patch("train_discrete_fraction.Fraction",side_effect=deny), \
             patch("train_discrete_gcd.gcd",side_effect=deny):
            cases=[
                (("1","10","1","11","add"),(False,"101","110")),
                (("1","11","11","100","subtract"),(True,"101","1100")),
                (("11","100","11","100","subtract"),(False,"0","1")),
            ]
            for a,want in cases:
                d=demo(*STACK,*a)
                self.assertEqual(d["status"],"ok")
                self.assertEqual(tuple(d[k] for k in ("negative","numerator_bits","denominator_bits")),want)
            d=demo(*STACK,"1","0","1","1","subtract")
            self.assertEqual(d["status"],"zero_denominator")
            self.assertIsNone(d["numerator_bits"])

    def test_audit_matches_seals_and_all_midpoints(self):
        data=json.loads((ROOT/"reports/neural-discrete-rational-evidence.json").read_text())
        seals=json.loads((ROOT/"reports/neural-discrete-rational-seal.json").read_text())
        self.assertEqual(len(data),2)
        for one in data.values():
            self.assertEqual(sum(x["batch_correct"] for x in one["local"]),12)
            for key,row in one["results"].items():
                self.assertEqual({k:row[k] for k in seals[key]},seals[key])
                self.assertTrue(all(row[k]==row["n"] for k in
                    ("exact","left_products","right_products","denom_products","unreduced_magnitude")))
