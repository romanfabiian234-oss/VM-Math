import unittest
from bbh_order import predict

class BBHOrderTest(unittest.TestCase):
    def test_entailed_option(self):
        q="There are three books: tall book, short book, and wide book. The short book is leftmost. The tall book is to the right of the wide book. Options:\n(A) The wide book is middle.\n(B) The short book is middle.\n(C) The tall book is middle."
        self.assertEqual(predict(q,3),("(A)",1))
        with self.assertRaises(ValueError):
            predict(q.replace("The tall book is to the right of the wide book.","A new undecipherable rule applies."),3)

    def test_refuse_nonunique_option(self):
        q="There are three books: tall book, short book, and wide book. The short book is leftmost. Options:\n(A) The wide book is middle.\n(B) The short book is middle.\n(C) The tall book is middle."
        with self.assertRaises(ValueError):predict(q,3)
