import unittest
from box_squares import certify,expanded,check


class SquareProof(unittest.TestCase):
    def test_factored_certificate_is_checked_against_original(self):
        box=((-1,1),(-1,1))
        fs=[(1,{(1,0):1}),(4,{(0,1):1,(2,0):-1})]
        p=expanded(fs,2)
        got=certify(p,box,fs,2)
        self.assertEqual((got.lo,got.hi),(2,2))
        self.assertTrue(check(p,box,fs,2,got))
        self.assertFalse(check(p,box,fs,3,got))
