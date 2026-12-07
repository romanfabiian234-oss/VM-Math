import unittest
try:
    import torch
except ImportError:
    torch=None
if torch is not None:
    from graph_scale import rounded_ties
    from graph_rank import graphs,Rank

@unittest.skipIf(torch is None,"optional CPU torch dependency")
class GraphScaleTest(unittest.TestCase):
    def test_at_least_one_indistinguishable_interior_pair(self):
        rows=graphs(1,4,(13,),(0,),padded=13)
        self.assertEqual(rounded_ties(Rank().eval(),rows,4),4)
