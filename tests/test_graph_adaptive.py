import unittest
try:
    import torch
except ImportError:
    torch=None
if torch is not None:
    from graph_adaptive import valid,kahn,adaptive
    from graph_rank import Rank,graphs

@unittest.skipIf(torch is None,"optional CPU torch dependency")
class AdaptiveRankTest(unittest.TestCase):
    def test_proof_excludes_wrong_and_incomplete_candidates(self):
        self.assertFalse(valid([1,0,2],[(0,1)],3))
        self.assertFalse(valid([0,1,1],[(0,1)],3))
        self.assertIsNone(kahn([(0,1)],3))
        self.assertEqual(kahn([(0,1),(1,2)],3),[0,1,2])

    def test_random_model_cannot_bypass_exact_guard(self):
        data=graphs(123,6,(7,9),(0,.4))
        e=[[(i,j) for i,j in zip(*row[0].nonzero())] for row in data]
        y,_=adaptive(Rank().eval(),data,e)
        self.assertEqual(y,[row[4] for row in data])
