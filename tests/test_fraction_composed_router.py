import json
from pathlib import Path
import unittest

from train_fraction_focus import checksums
from train_fraction_composed_router import freeze


class ComposedFractionRouteTest(unittest.TestCase):
    def test_pair_seals_and_same_query(self):
        d=freeze()
        for a,b in zip(d["inflected_compatibility_twins"][::2],d["inflected_compatibility_twins"][1::2]):
            self.assertEqual(a[0].split(" <break> ")[1],b[0].split(" <break> ")[1])
            self.assertEqual(a[4],b[4]);self.assertNotEqual(a[5],b[5])
        known=json.loads((Path(__file__).resolve().parents[1]/"reports/neural-fraction-composed-router-seal.json").read_text())
        self.assertEqual({k:checksums(v) for k,v in d.items()},known)
