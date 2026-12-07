import unittest

import torch
from field_phase import Field, fitting_data, learn_zero, panel, tree


class FieldTests(unittest.TestCase):
    def setUp(self):
        self.p = 17
        self.table, self.split = panel(self.p, 1061)
        self.zero = learn_zero(self.table, self.split == 0)

    def test_absorber_fit_independent_of_unseen_targets(self):
        changed = self.table.clone()
        changed[:,self.split!=0] = -1
        self.assertEqual(self.zero, learn_zero(changed,self.split==0))
        self.assertTrue(torch.equal(self.split,self.split.T))
        self.assertTrue((self.table[3,:,self.zero] == self.p).all())
        for a,b,_ in fitting_data(self.p,changed,self.split,self.zero,"dual"):
            self.assertTrue((self.split[a,b] == 0).all())

    def test_multiplicative_zero_and_division_rejection(self):
        m = Field(self.p,self.zero)
        a = torch.arange(self.p)
        z = torch.full_like(a,self.zero)
        self.assertTrue((m.infer(a,z,1) == self.zero).all())
        self.assertTrue((m.infer(z,a,1) == self.zero).all())
        self.assertTrue((m.infer(a,z,3) == self.p).all())
        self.assertEqual(int(m.infer(z,a,3)[self.zero]), self.p)
        self.assertTrue((m.infer(z[a!=self.zero],a[a!=self.zero],3) == self.zero).all())

    def test_tree_matches_oracle_if_every_operation_is_correct(self):
        class Oracle(Field):
            def infer(_,a,b,op):
                return self.table[op,a,b]
        result = tree(Oracle(self.p,self.zero), self.table,self.split,4,"inverse",831)
        self.assertGreater(result["invalid_n"],0)
        self.assertGreater(result["valid_n"],0)
        self.assertEqual(result["valid_n"],result["valid_correct"])
        self.assertEqual(result["invalid_n"],result["invalid_refused"])
        self.assertEqual(result["false_refusals"],0)
