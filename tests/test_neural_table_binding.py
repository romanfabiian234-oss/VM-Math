import unittest

import numpy as np
import torch

from audit_table_role_binding_shifts import audit
from train_table_role_binding import Bind, sample


class BindingTest(unittest.TestCase):
    def test_new_name_and_value_counterfactual(self):
        just_in = sample(np.random.default_rng(123), 32, 8, 5, "new_keys", (3,))
        r, c, x, q, y, p = just_in
        self.assertEqual(tuple(x.shape), (32, 8, 5))
        self.assertTrue(bool((r % 5 == 0).all() and (c % 5 == 0).all()))
        self.assertTrue(bool((p[:, 0] != p[:, 1]).all()))
        self.assertTrue(torch.equal(q[:, 1], c[torch.arange(len(p)), p[:, 2]]))
        result = audit(Bind().eval(), just_in)
        self.assertLess(result["max_permuted_score_delta"], 1e-5)
        self.assertEqual(result["role_argmax_changes_on_permutation"], [0, 0, 0])
        self.assertEqual(result["paired_correct_with_all_roles"] + result["paired_correct_without_all_roles"],
                         result["both"])

    def test_identical_values_are_rejected(self):
        d = sample(np.random.default_rng(123), 4, 4, 3, "known", (0, 1, 2))
        d[2].zero_()
        with self.assertRaisesRegex(ValueError, "unchanged comparison"):
            audit(Bind().eval(), d)
