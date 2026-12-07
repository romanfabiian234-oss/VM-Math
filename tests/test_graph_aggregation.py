import unittest
try:
    import torch
except ImportError:
    torch=None
if torch is not None:
    from graph_aggregation import max_aggregate,inflate
    from graph_rank import graphs

@unittest.skipIf(torch is None,"optional CPU torch dependency")
class GraphAggregationTest(unittest.TestCase):
    def test_empty_max_no_spurious_zero(self):
        h=torch.tensor([[[-2.],[-3.]]])
        edges=torch.tensor([[[False,True],[False,False]]])
        self.assertEqual(max_aggregate(h,edges).tolist(),[[[-3.],[0.]]])

    def test_redundant_edges_keep_label(self):
        base=graphs(94,4,(7,),(0,))
        adjusted=inflate(base,5,1.)
        for a,b in zip(base,adjusted,strict=True):
            self.assertEqual(a[4],b[4])
            self.assertEqual(b[0].sum(),21)
