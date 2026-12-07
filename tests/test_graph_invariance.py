import unittest
try:
    import torch
except ImportError:
    torch=None
if torch is not None:
    from graph_invariance import compare
    from graph_rank import Rank,graphs

@unittest.skipIf(torch is None,"optional CPU torch dependency")
class InvarianceTest(unittest.TestCase):
    def test_identity_pair_has_no_shift(self):
        rows=graphs(9,5,(7,9),(0,.2))
        r=compare(Rank().eval(),rows,rows)
        self.assertEqual(r["mean_score_shift"],0)
        self.assertEqual(r["pair_agree"],5)
        self.assertEqual(r["base_exact"],r["edited_exact"])
