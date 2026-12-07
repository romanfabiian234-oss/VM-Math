import unittest,numpy as np
from swap_intent import vector,NEAR,measure

class SwapIntentTest(unittest.TestCase):
    def test_opposite_meanings_share_unordered_words(self):
        a,b=NEAR[0][0],NEAR[1][0]
        self.assertTrue(np.array_equal(vector(a,False),vector(b,False)))
        self.assertFalse(np.array_equal(vector(a,True),vector(b,True)))

    def test_an_unnecessary_update_changes_state(self):
        q=[[(0,1,False,"they did not swap the cards")]]
        r=measure(q,"keyword",None)
        self.assertEqual(r["false_updates"],1)
        self.assertEqual(r["exact_final_state"],0)
