import unittest

import torch

from train_table_role_pair_consistency import agreement,next_pair_sets


class PairConsistencyTest(unittest.TestCase):
    def test_pair_kl_is_identity_zero_and_clean_target_no_grad(self):
        a=torch.tensor([[1.,3.,-2.]],requires_grad=True)
        b=torch.tensor([[1.,2.,-2.]],requires_grad=True)
        same=agreement([a]*3,[a]*3)
        self.assertLess(abs(same.item()),1e-6)
        d=agreement([a]*3,[b]*3)
        self.assertGreater(d.item(),0.)
        d.backward()
        self.assertIsNone(a.grad)
        self.assertIsNotNone(b.grad)

    def test_new_aliases_preserve_labels_and_numeric_values(self):
        hold=next_pair_sets()
        for seed in ("943111","943112"):
            clean=hold[f"{seed}:clean"][0]
            for alias in ("double","triple","left","right"):
                for a,b in zip(clean,hold[f"{seed}:{alias}"][0]):
                    for j in (0,2,4,5,6):
                        self.assertTrue(torch.equal(a[j],b[j]))
