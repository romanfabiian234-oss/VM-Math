import unittest
from train_paired_replay import sample


class PairedReplaySampling(unittest.TestCase):
    def test_same_ordinary_prefix_and_adjacent_pairs(self):
        a,b=sample(900,220,32,37,52,"ordinary")
        c,d=sample(900,220,32,37,52,"replay")
        self.assertEqual(len(a),32)
        self.assertEqual(len(b),0)
        self.assertEqual(c.tolist(),a[:24].tolist())
        self.assertEqual(len(d),8)
        self.assertTrue(all(x%2==0 and y==x+1 for x,y in zip(d[::2],d[1::2],strict=True)))
