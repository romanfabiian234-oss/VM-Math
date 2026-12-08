import json
from pathlib import Path
import unittest

import numpy as np

from train_fraction_history import hash_packet,panels,temporal


class HistoryRoutingTest(unittest.TestCase):
    def test_intervention_changes_only_actor_not_operators_or_roles(self):
        for held in (False,True):
            for op in range(3):
                a=temporal(np.random.default_rng(173+op),op,False,held)
                b=temporal(np.random.default_rng(173+op),op,True,held)
                self.assertEqual(a[1:],b[1:])
                self.assertEqual(a[0].replace("<b>","<a>"),b[0])
                self.assertIn("<b>",a[0])

    def test_independent_panel_hashes(self):
        manifest=json.loads((Path(__file__).resolve().parents[1]/"reports/neural-fraction-history-seal.json").read_text())
        self.assertEqual({k:hash_packet(v) for k,v in panels().items()},manifest)
