import unittest
import numpy as np
try:
    import torch
except ImportError:
    torch=None
if torch is not None:
    from graph_rank import Rank,graphs,tensors

@unittest.skipIf(torch is None,"optional CPU torch dependency")
class GraphRankTest(unittest.TestCase):
    def test_generated_edges_and_masks(self):
        a,x,m,gold,seq=graphs(5,1,(7,),(0,))[0]
        self.assertEqual(int(a.sum()),6)
        self.assertEqual(int(m.sum()),7)
        self.assertEqual(list(np.argsort(gold[:7])),seq)
        self.assertTrue(all(a[i,j] for i,j in zip(seq[:-1],seq[1:])))

    def test_equivariance(self):
        torch.manual_seed(7)
        network=Rank().eval()
        a,x,m,_=tensors(graphs(5,1,(7,),(.4,)))
        p=torch.tensor([1,3,5,6,7,8,2,4,0])
        with torch.no_grad():
            u=network(a,x,m,4)
            v=network(a[:,p][:,:,p],x[:,p],m[:,p],4)
        self.assertTrue(torch.allclose(v,u[:,p],atol=1e-6))
