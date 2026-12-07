import unittest

from ledger_grouped import grouped
from ledger_grouped_probe import panel
from ledger_bounds_probe import brute


class LedgerGroupedTest(unittest.TestCase):
    def test_small_full_worlds(self):
        for kind in ('distinct','repeated','mixed_zero'):
            for w,t,b in panel(251034,kind,65):
                self.assertEqual(grouped(w,t,base=b).values,brute(w,t,b))

    def test_signed_transfer_and_zero_observation(self):
        w=((-2,3),(2,4),(2,6),(0,-5),(0,8))
        self.assertEqual(grouped(w,2).values,brute(w,2,0))

    def test_explicit_operation_cap(self):
        answer=grouped(((1,2),(2,-1),(3,6),(4,8)),5,max_branches=1)
        self.assertEqual((answer.status,answer.values),('unresolved',None))
