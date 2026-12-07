import unittest
from bbh_swap_reverse import backwards,index,indexed,sample
from bbh_swaps import exact,parse

class SwapReverseTest(unittest.TestCase):
    def test_many_queries(self):
        initial,moves,queries=sample(7,39,1)
        engine=index(moves)
        want=exact(initial,moves)
        for q in queries:
            self.assertEqual(want[q],backwards(initial,moves,q))
            self.assertEqual(want[q],indexed(initial,engine,q,len(moves))[0])

    def test_sport_grammar(self):
        q="At the start of the match: Ana is playing left winger, Beno is playing stopper, and Ciro is playing fullback. Then, Ana and Beno trade positions. At the end, Ana is playing\nOptions:\n(A) left winger\n(B) stopper\n(C) fullback"
        a,b,n,_=parse(q,3,2)
        self.assertEqual(backwards(a,b,n),"stopper")
