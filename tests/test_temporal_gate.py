import unittest
from temporal_gate import normalize

class TemporalGateTest(unittest.TestCase):
    def test_unknown_and_negation_do_not_get_guessed(self):
        for text in ("ahead of","not not before","possibly before","before or after"):
            self.assertIsNone(normalize(text,True))
        self.assertIsNone(normalize("not before",False))
        self.assertEqual(normalize("not before",True),1)
        self.assertEqual(normalize("not after",True),0)
        self.assertEqual(normalize("immediately following",True),1)
