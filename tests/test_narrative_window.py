import unittest
from narrative_window import timed,plain_with_scope
from narrative_ground_probe import slot


class NarrativeWindow(unittest.TestCase):
    def test_jumbled_order_after_close_ignored(self):
        t="On day 9, Mira received 40 grams. On day 1, Mira gave Tova 2 grams. On day 0, Mira started with 8 grams."
        q="What is the amount for Mira in grams at the end of day 1?"
        self.assertEqual(timed(t,q).amount,6)

    def test_no_fractional_boxes(self):
        p,q,v,_=slot(70211,"new-ledger-space")
        self.assertIsNone(v)
        self.assertIsNone(plain_with_scope(p,q))

    def test_same_numbers_different_window(self):
        a="Mira started with 5 grams. After the question's closing time, Mira received 4 grams."
        q="What is the final amount for Mira in grams?"
        self.assertEqual(plain_with_scope(a,q),5)
        b=a.replace("After the question's closing time, Mira","Mira")
        self.assertEqual(plain_with_scope(b,q),9)
