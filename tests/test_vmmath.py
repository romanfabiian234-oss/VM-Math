from fractions import Fraction
from pathlib import Path
import tempfile
import unittest

import numpy as np

from tasks import HOLDOUT, SPLITS, TRAIN, panel, oracle
from train import train
from vmmath import OPS, execute, features, forward, init, load_model, loss_grad, parse, predict, solve


class Prototype(unittest.TestCase):
    def test_operand_direction(self):
        self.assertEqual(execute(12,[("sub",7),("rdiv",2)]), Fraction(2,5))
        self.assertEqual(execute(12,[("rsub",7),("div",2)]), Fraction(-5,2))

    def test_oracle_independent_reference(self):
        for split in SPLITS:
            for t in panel(split):
                a,cs=parse(t.prompt)
                self.assertEqual(str(execute(a,[(OPS[i],row[1]) for i,row in zip(t.labels,cs)])),t.answer)

    def test_random_model_not_exact_oracle(self):
        xs=np.stack([features(parse("Start at 2; "+t.format(n=3))[1][0][0]) for row in TRAIN for t in row])
        expect=np.repeat(np.arange(6),4)
        np.testing.assert_array_equal(predict(init(7),xs,3)[2],3)
        self.assertLess(int((predict(init(7),xs,3)[0]==expect).sum()),len(xs))

    def test_adaptive_equivalence_at_high_cutoff(self):
        p=init(7)
        x=np.stack([features("subtract num from the result"),features("add num to the value")])
        for k,v in zip(predict(p,x,3),predict(p,x,3,1.0)):
            np.testing.assert_array_equal(k,v)
        self.assertTrue(np.all(predict(p,x,3,0.0)[2]==1))

    def test_analytic_gradient(self):
        p=init(124)
        x=np.stack([features("add num to the value"),features("divide num by the value")])
        y=np.array([0,5])
        _,g=loss_grad(p,x,y,3)
        def objective():
            return sum(-np.log(r[np.arange(len(y)),y]).mean() for r in forward(p,x,3)[1])/3
        for key,idx in (("rec",(0,3)),("out",(3,1)),("in_b",(5,))):
            old=float(p[key][idx]); eps=.003
            p[key][idx]=old+eps; l=objective()
            p[key][idx]=old-eps; r=objective()
            p[key][idx]=old
            self.assertAlmostEqual(float(g[key][idx]),(l-r)/(2*eps),delta=.00015)

    def test_resume_exact_including_optimizer(self):
        with tempfile.TemporaryDirectory() as tmp:
            a,b=(Path(tmp)/i for i in ("full.npz","partial.npz"))
            contract=dict(seed=7,style="ordered",depth=3,expanded=False)
            train(a,**contract,until=17)
            train(b,**contract,until=6)
            train(b,**contract,until=17,resume=True)
            with np.load(a,allow_pickle=False) as z, np.load(b,allow_pickle=False) as w:
                for name in z.files: np.testing.assert_array_equal(z[name],w[name])
            with self.assertRaisesRegex(ValueError,"resume contract"):
                train(b,**(contract|{"seed":8}),until=18,resume=True)
            load_model(b)

    def test_no_duplicate_surface_templates(self):
        self.assertFalse(set(x for row in TRAIN for x in row)&set(x for row in HOLDOUT for x in row))

    def test_parser_rejects_malformed(self):
        for invalid in ("", "Start at 4", "Start at 4; add 2 and 3",
                        "Start at 2; add 4.5", "Start at 2; add 333333333333333",
                        "Start at 2; add 4;"):
            with self.subTest(invalid=invalid),self.assertRaises(ValueError):
                parse(invalid)
        with self.assertRaises(ZeroDivisionError):
            execute(1,[("div",0)])

    def test_bag_of_words_cannot_identify_direction(self):
        a="subtract num from the current value"
        b="subtract the current value from num"
        np.testing.assert_array_equal(features(a,"bag"),features(b,"bag"))
        self.assertFalse(np.array_equal(features(a),features(b)))

    def test_trained_checkpoint_smoke(self):
        p=Path("checkpoints/recurrent.npz")
        if not p.exists(): self.skipTest("run ./run-night.sh to generate checkpoint")
        self.assertEqual(solve("Start at 12; subtract 7 from the current value; divide 2 by the current value",p)["answer"],"2/5")


if __name__=="__main__": unittest.main()
