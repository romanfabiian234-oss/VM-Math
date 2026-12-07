import unittest
from box_dispatch import choose
from box_squares import expanded


class RoutedBox(unittest.TestCase):
    def test_wrong_certificate_does_not_replace_objective(self):
        b=((-1,1),(-1,1))
        f=[(1,{(1,0):1})]
        p=expanded(f,1)
        v=choose(p,b,parts=f,offset=2)
        self.assertTrue(v.factor_rejected)
        self.assertEqual((v.route,v.hi),("quadratic",1))
