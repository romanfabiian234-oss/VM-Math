"""V94 extension history/clocks/verification without fitting."""
from collections import OrderedDict
import unittest
import torch

from train_neural_dag_budget_v94 import exact_equal,extension_schedule


class DagBudgetTrainerTests(unittest.TestCase):
    def test_450_termination_is_inherited_never_an_extension_update(self):
        self.assertEqual(extension_schedule(450,terminal=True),[])
        self.assertEqual(extension_schedule(451,terminal=True),[451])
        self.assertEqual(extension_schedule(651,terminal=True),[500,600,651])
        self.assertEqual(extension_schedule(651,terminal=False),[500,600])
        self.assertEqual(extension_schedule(1800,terminal=True)[-1],1800)
        with self.assertRaises(ValueError):
            extension_schedule(449,terminal=False)

    def test_exact_native_portable_moments_and_rng(self):
        good={"model":{"x":torch.tensor([1.])},"optimizer":{5:{"step":torch.tensor(450.)}},
              "rng":torch.tensor([2],dtype=torch.uint8)}
        exact=dict(good,model=OrderedDict(x=torch.tensor([1.])))
        self.assertTrue(exact_equal(good,exact))
        self.assertFalse(exact_equal(good,dict(good,rng=torch.tensor([3],dtype=torch.uint8))))
        self.assertFalse(exact_equal(good,dict(good,optimizer={5:{"step":torch.tensor(451.)}})))
        self.assertFalse(exact_equal(good,dict(good,model={"x":torch.tensor([1.],dtype=torch.float64)})))


if __name__=="__main__":
    unittest.main()
