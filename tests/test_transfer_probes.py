import unittest

from transfer_roles import SHAPES, NAMES, assess, examples, features
from transfer_validity import panel, score


class TransferProbeTest(unittest.TestCase):
    def test_disjoint_complete_frames_and_names(self):
        self.assertTrue(set(SHAPES['train']).isdisjoint(set.union(*(set(x) for k,x in SHAPES.items() if k!='train'))))
        self.assertTrue(all(set(x).isdisjoint(NAMES['train']) for k,x in NAMES.items() if k!='train'))

    def test_normalized_names_no_effect(self):
        a=features('Bea received 3 credits from Ada.',('Bea','Ada'),True)
        b=features('Mila received 98 credits from Nico.',('Mila','Nico'),True)
        self.assertTrue((a==b).all())

    def test_negative_cases_do_not_count_as_observed_transfers(self):
        r=assess(list(examples('unsupported',5,29,4)),lambda t,o:0,unsupported=True)
        self.assertEqual((r['attempts_on_unsupported'],r['exact_ledger']), (20,0))

    def test_pair_scoring_requires_both_decisions(self):
        rows=panel('contrast',8,4)
        self.assertEqual(score(rows,lambda t,o:True)['right_both'],0)
        self.assertEqual(score(rows,lambda t,o:True)['unsafe_accept'],8)
