import unittest

from audit_temporal_rank_causal_v36 import rank_replacement


class TemporalRankInterventionTests(unittest.TestCase):
    def test_reordering_preserves_rank_values_and_distractor(self):
        import torch
        t=torch.tensor([[[.2],[.9],[-.5],[.1],[-.1],[0.]]])
        order=[4,0,3,2]
        resequenced=rank_replacement(t,order,5,'resequence')
        reversed_ranks=rank_replacement(t,order,5,'reverse')
        ideal=rank_replacement(t,order,5,'ideal')
        self.assertTrue(torch.equal(resequenced[0,order,0],t[0,order,0].sort().values))
        self.assertTrue(torch.equal(reversed_ranks[0,order,0],t[0,order,0].sort(descending=True).values))
        self.assertTrue(torch.equal(ideal[0,order,0],torch.linspace(-.5,.5,4)))
        for x in (resequenced,reversed_ranks,ideal):
            self.assertTrue(torch.equal(x[0,[1,5]],t[0,[1,5]]))
        self.assertTrue(torch.equal(t[0,order,0],torch.tensor([-.1,.2,.1,-.5])))
        with self.assertRaises(ValueError):
            rank_replacement(t,[0,1,2,5],5,'resequence')
