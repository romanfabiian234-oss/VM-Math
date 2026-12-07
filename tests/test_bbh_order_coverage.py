import unittest
from bbh_order import predict

class CoverageTest(unittest.TestCase):
    def test_articles_and_plural_verb(self):
        q="There are three objects: a teal lamp, an orange lamp, and a white lamp. The teal lamp is leftmost. The orange lamp is to the right of the white lamp. Options:\n(A) The teal lamp is middle\n(B) The orange lamp is middle\n(C) The white lamp is middle"
        self.assertEqual(predict(q,3,True),("(C)",1))
        with self.assertRaises(ValueError):
            predict(q.replace("an orange lamp","a black lamp"),3,True)
        p="There are three fruits: apples, plums, and grapes. The apples are cheapest. The plums are less expensive than the grapes. Options:\n(A) The apples are most expensive\n(B) The plums are most expensive\n(C) The grapes are most expensive"
        self.assertEqual(predict(p,3,True),("(C)",1))
