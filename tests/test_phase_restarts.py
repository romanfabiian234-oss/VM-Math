import unittest
try:
    import torch
    from phase_restarts import choose,partitions
except ModuleNotFoundError as exc:
    if exc.name != "torch": raise
    torch=None


@unittest.skipIf(torch is None,"optional PyTorch CPU dependency")
class PhaseRestarts(unittest.TestCase):
    def test_disjoint_symmetric_partitions(self):
        for mod in (17,31,61):
            p=partitions(mod)
            train,dev,test=p[4:7]
            self.assertTrue(((train.int()+dev.int()+test.int())==1).all())
            for m in (train,dev,test):
                self.assertTrue(m.any())
                both=m.reshape(2,mod,mod)
                self.assertTrue((both[0]==both[1]).all() and (both[0]==both[0].T).all())

    def test_selection_ignores_test_scores_and_breaks_ties(self):
        pool=[{"dev_correct":2,"dev_loss":.1,"test_correct":99},
              {"dev_correct":3,"dev_loss":.7,"test_correct":0},
              {"dev_correct":3,"dev_loss":.3,"test_correct":0},
              {"dev_correct":3,"dev_loss":.3,"test_correct":99}]
        self.assertEqual(choose(pool),2)


if __name__=="__main__":unittest.main()
