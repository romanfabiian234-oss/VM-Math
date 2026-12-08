import unittest
import json
from pathlib import Path

import torch

from train_table_comparison_factor import Compare, FIT, HOLD, seal


class TableComparisonTest(unittest.TestCase):
    def test_panel_split_seals_and_exact_quartets(self):
        self.assertFalse(set(FIT) & set(HOLD))
        for j in range(4):
            self.assertEqual({p[j] for p in FIT}, set(range(4)))
        panels=seal()
        known=json.loads((Path(__file__).resolve().parents[1]/"reports/neural-table-comparison-seal.json").read_text())
        self.assertEqual({k:h for k,(_,h) in panels.items()},known)
        for key,(rows,_) in panels.items():
            q=rows[0][3]
            self.assertTrue(torch.equal(rows[0][2],rows[1][2]))
            self.assertTrue(q.ne(rows[1][3]).sum(1).eq(1).all().item())
            self.assertTrue(torch.equal(rows[0][3], rows[4][3]))
            self.assertTrue(torch.equal(rows[0][4],rows[3][4]))
            expected = rows[0][4] if key.endswith("ties") else ~rows[0][4]
            self.assertTrue(torch.equal(rows[1][4],expected))

    def test_factorized_readout_antisymmetry_at_identical_confidence(self):
        model=Compare("factor")
        a,b=torch.tensor([.3,.2,3.]),torch.tensor([4.,.2,.1])
        op=torch.tensor([1.,2.,3.])
        v=model.readout(a,b,op)
        self.assertTrue(torch.equal(v,-model.readout(b,a,op)))
        self.assertTrue(torch.equal(v,-model.readout(a,b,-op)))
        self.assertEqual(v[1].item(),0.)
        self.assertEqual(sum(x.numel() for x in Compare("free").parameters()),sum(x.numel() for x in model.parameters()))
