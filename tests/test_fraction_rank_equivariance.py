import json
from pathlib import Path
import unittest

import torch

from train_fraction_rank_equivariance import EquivariantRank,panels,A
from train_fraction_candidate_ranker import seal


class RankEquivarianceTests(unittest.TestCase):
    def test_swapping_two_vectors_only_requires_invariance_of_add(self):
        net=EquivariantRank("symmetric").eval()
        torch.manual_seed(381)
        l=torch.randn(4,9,40);r=torch.randn(4,9,40);q=torch.randn(4,40)
        a=net.pair_scores(l,r,q);b=net.pair_scores(r,l,q)
        self.assertTrue(torch.equal(a[:,A],b[:,A]))
        self.assertFalse(torch.equal(a[:,3:],b[:,3:]))

    def test_independent_seals(self):
        manifest=json.loads((Path(__file__).resolve().parents[1]/"reports/neural-fraction-rank-equivariance-seal.json").read_text())
        self.assertEqual({k:seal(v) for k,v in panels().items()},manifest)
