import unittest

from ledger_certificate import certified
from ledger_certificate_probe import panel
from ledger_bounds_probe import brute


class LedgerCertificateTest(unittest.TestCase):
    def test_negative_sign_offset_and_rational_slope(self):
        result=certified(((-4,-2),(2,1),(2,1)),-2,base=7,budget=1)
        self.assertEqual((result.path,result.result.values),('complete-prefix',(6,6)))

    def test_gcd_is_not_a_sufficiency_check(self):
        result=certified(((3,3),(5,5)),4,budget=16)
        self.assertEqual((result.path,result.result.status),('search','inconsistent'))

    def test_nothing_is_inferred_from_incomplete_budget(self):
        got=certified(((1,1),(8,8),(11,11)),10,budget=1)
        self.assertEqual((got.result.status,got.result.values),('unresolved',None))

    def test_stratified_reference(self):
        for k in ('dense','sparse','off-grid','general'):
            for w,obs,b in panel(812776,k,55):
                self.assertEqual(certified(w,obs,base=b).result.values,brute(w,obs,b))
