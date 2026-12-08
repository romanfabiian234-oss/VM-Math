import json
from pathlib import Path
import unittest

from train_fraction_focus import checksums
from train_fraction_subwords import chunks,panels,V


class FractionSubwordTest(unittest.TestCase):
    def test_true_morpheme_sharing_is_not_opaque_hash_control(self):
        base,form="subtract","subtracting"
        self.assertIn(base,V)
        self.assertNotIn(form,V)
        def overlap(mode):
            return len(set(chunks(base,mode))&set(chunks(form,mode))-{0})
        self.assertGreater(overlap("subword"),overlap("opaque"))

    def test_sealed_panels(self):
        expected=json.loads((Path(__file__).resolve().parents[1]/"reports/neural-fraction-subwords-seal.json").read_text())
        self.assertEqual({k:checksums(d) for k,d in panels().items()},expected)
