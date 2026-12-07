import unittest

from ledger_lattice import bezout,possible_lattice,screened_joint
from ledger_lattice_probe import cases
from ledger_joint_probe import forward


class LedgerLatticeTest(unittest.TestCase):
    def test_bezout_handles_negative_values(self):
        for a in range(-20,21):
            for b in range(-20,21):
                g,x,y=bezout(a,b)
                self.assertGreaterEqual(g,0)
                self.assertEqual(g,a*x+b*y)

    def test_only_joint_constraint_rejects(self):
        self.assertFalse(possible_lattice(((1,1),(1,3)),(2,3)))
        self.assertTrue(possible_lattice(((1,1),(1,3)),(2,4)))

    def test_in_lattice_not_always_feasible(self):
        w=((1,1,2),(1,3,4))
        self.assertTrue(possible_lattice(((1,1),(1,3)),(1,-1)))
        self.assertEqual(screened_joint(w,(1,-1)).status,'inconsistent')

    def test_no_valid_observation_false_reject(self):
        for k in ('coupled','rank_one','gaps','random'):
            for w,q,b in cases(997161,k,53):
                self.assertEqual(screened_joint(w,q,base=b).values,forward(w,q,b))
