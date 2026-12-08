import unittest

import torch

from paired_gradient import gradient_statistics, set_domain_gradients, synthetic_scale
from train_paired_replay import sample


class PairedGradientTests(unittest.TestCase):
    def test_fixed_is_the_gradient_of_weighted_domain_means(self):
        p=torch.nn.Parameter(torch.tensor([1.,-1.]))
        q=torch.nn.Parameter(torch.tensor([2.]))
        dormant=torch.nn.Parameter(torch.tensor([0.]))
        named=[("enc.core",p),("op.only",q),("unused",dormant)]

        def losses():
            return p.square().mean(), (10*p).sum()+q.square().mean()

        real,syn=losses()
        want=torch.autograd.grad(.75*real+.25*syn,(p,q))
        real,syn=losses()
        scale,stats=set_domain_gradients(named,real,syn,capped=False,by_group=True)
        self.assertEqual(scale,1.)
        self.assertTrue(torch.allclose(p.grad,want[0]))
        self.assertTrue(torch.allclose(q.grad,want[1]))
        self.assertIsNone(dormant.grad)
        self.assertGreater(stats["all"]["synthetic_norm"],stats["encoder"]["synthetic_norm"])
        self.assertEqual(stats["operation_and_operands"]["real_norm"],0.)
        self.assertIsNone(stats["operation_and_operands"]["cos"])

    def test_cap_uses_actual_global_norm_before_mix(self):
        real=torch.nn.Parameter(torch.tensor([0.]))
        other=torch.nn.Parameter(torch.tensor([0.]))
        named=[("enc.real",real),("op.other",other)]
        scale,stats=set_domain_gradients(named,3*real.sum(),-5*real.sum()+12*other.sum(),
                                        capped=True,by_group=True)
        self.assertAlmostEqual(scale,3/13)
        self.assertAlmostEqual(stats["all"]["cos"],-5/13)
        self.assertAlmostEqual(stats["all"]["synthetic_norm"]*scale,stats["all"]["real_norm"])
        self.assertAlmostEqual(float(real.grad),2.25-1.25*scale,places=6)
        self.assertAlmostEqual(float(other.grad),3*scale,places=6)

    def test_zero_nonfinite_and_detached_measurement(self):
        self.assertEqual(synthetic_scale(0,2,capped=True),0.)
        self.assertEqual(synthetic_scale(0,0,capped=True),1.)
        self.assertEqual(synthetic_scale(2,1,capped=True),1.)
        with self.assertRaises(FloatingPointError):
            synthetic_scale(float("nan"),2,capped=False)
        a=torch.tensor([3.,4.])
        self.assertEqual(gradient_statistics([("enc.a",None)],(a,),(-a,))["all"],
                         dict(real_norm=5.,synthetic_norm=5.,cos=-1.))

    def test_modes_keep_exact_same_training_indices(self):
        for seed in (37,83):
            for step in (1,100,850):
                ref=sample(80,32,32,seed,step,"replay")
                for mode in ("fixed-grad","capped-grad"):
                    actual=sample(80,32,32,seed,step,mode)
                    self.assertEqual([a.tolist() for a in ref],[a.tolist() for a in actual])
                self.assertEqual(tuple(map(len,ref)),(24,8))


if __name__=="__main__":
    unittest.main()
