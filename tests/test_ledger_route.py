import unittest
from random import Random

from ledger_joint_probe import forward
from ledger_route import solve
from ledger_route_probe import sample


class LedgerRouteTest(unittest.TestCase):
    def test_routes_preserve_answers(self):
        rng=Random(279310)
        for mode in ('identified','wrong_checksum','gcd_block','crowded_end','dense_mixed','small'):
            for _ in range(15):
                w,q,_=sample(rng,mode,8)
                for first in ('adaptive','grouped','split'):
                    out=solve(w,q,first=first)
                    self.assertNotEqual(out.result.status,'unresolved')
                    self.assertEqual(out.result.values,forward(w,q,0))

    def test_limits_do_not_promote_partial_results(self):
        w=((2,7,1),(3,5,2),(4,6,5),(6,7,11))
        self.assertEqual(solve(w,(9,12),state_limit=1,world_limit=1,
                               certificates=False).result.status,'unresolved')
