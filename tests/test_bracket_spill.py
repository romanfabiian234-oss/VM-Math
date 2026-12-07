import unittest
from bracket_spill import Stack,chunked,panels

class SpillStackTest(unittest.TestCase):
    def test_exact_block_transition_and_restoration(self):
        s=Stack()
        for _ in range(80):s.push(3)
        for _ in range(60):self.assertEqual(s.pop(),3)
        for _ in range(50):s.push(1)
        for _ in range(50):self.assertEqual(s.pop(),1)
        for _ in range(20):self.assertEqual(s.pop(),3)
        self.assertTrue(s.empty())
        with self.assertRaises(IndexError):s.pop()

    def test_interleavings(self):
        for q,g in panels(777,12,120,60):
            self.assertEqual(chunked(q),g)
