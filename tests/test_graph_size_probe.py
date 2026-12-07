import unittest
import numpy as np
try:
    import torch
except ImportError:
    torch=None
if torch is not None:
    from graph_size_probe import capped
    from graph_rank import graphs,MAX

@unittest.skipIf(torch is None,"optional CPU torch dependency")
class SizeProbeTest(unittest.TestCase):
    def test_only_global_feature_is_changed(self):
        rows=graphs(2,4,(13,),(0,),padded=13)
        q=capped(rows)
        for original,new in zip(rows,q,strict=True):
            self.assertTrue(np.array_equal(original[0],new[0]))
            self.assertTrue(np.array_equal(original[1][:,:4],new[1][:,:4]))
            self.assertTrue(np.array_equal(original[1][:,5:],new[1][:,5:]))
            self.assertTrue(np.all(new[1][:,4]<=5/MAX+1e-7))
            self.assertEqual(original[4],new[4])
