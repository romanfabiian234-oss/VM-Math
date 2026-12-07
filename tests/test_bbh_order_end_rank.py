import unittest
from bbh_order import position

class RankFromEndTest(unittest.TestCase):
    def test_exact_index_and_out_of_bounds(self):
        self.assertEqual(position("second-to-last",5,True),3)
        self.assertEqual(position("third to last",7,True),4)
        for word,n in (("second-to-last",1),("first-to-last",5),("seventh-to-last",5)):
            with self.subTest(word=word,n=n),self.assertRaises(ValueError):
                position(word,n,True)
