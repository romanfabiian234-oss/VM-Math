import unittest
from bbh_swaps import parse,exact

class SwapVerbTest(unittest.TestCase):
    def test_added_verbs_and_rejected_unknown(self):
        q="At the start: Ana gets the green book, Beno gets the yellow book, and Ciro gets the blue book. First, Ana and Beno switch books. At the end, Ana has\nOptions:\n(A) green book\n(B) yellow book\n(C) blue book"
        with self.assertRaises(ValueError):parse(q,3,False)
        i,m,a,_=parse(q,3,True)
        self.assertEqual(exact(i,m)[a],"yellow")
        with self.assertRaises(ValueError):parse(q.replace("switch books","lend books"),3,True)
