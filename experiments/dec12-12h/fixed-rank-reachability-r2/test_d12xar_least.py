import unittest
from itertools import permutations
import d12xar_least as L
K=L.K

class Witness(unittest.TestCase):
    def test_certificates(self):
        found=dict(zip(K.UNIQUE,L.basis(),strict=True));self.assertTrue(K.check(found))
        self.assertEqual(len(set(found.values())),31)
        self.assertEqual(max(map(max,found.values())),22)
        self.assertEqual(sum(map(len,L.closures())),97)
        self.assertEqual(sum(e in K.implied(d)for d in K.DOM for e in K.DOM),10818)
        found[K.T]=(1,2,3)
        with self.assertRaises(ValueError):K.check(found)

    def test_lower_bound(self):
        for d,world in zip(K.UNIQUE,L.basis(),strict=True):
            i,z=L.separating_priorities(d)
            def canwin(x):
                return max((j for j,p in enumerate(K.PLANS)if K.exact(p,x)is not None),key=z.__getitem__)==i
            self.assertEqual([x for x in L.basis()if canwin(x)],[world])
            self.assertEqual(L.outcomes(z)[i],world)
            self.assertIsNone(L.blocker(z,i))

    def test_ties_and_disabled(self):
        self.assertEqual(L.outcomes([1]*144),{0:(4,6,11)})
        self.assertEqual(L.outcomes([None]*144),{None:(4,6,11)})
        z=[None]*144;z[3]=0.0
        self.assertEqual(set(L.outcomes(z)),{3,None})
        z[2]=-0.0
        self.assertEqual(set(L.outcomes(z)),{2})
        self.assertEqual(L.blocker(z,3),2)
        for v in [float('nan'),float('-inf'),True,'1']:
            z[3]=v
            with self.assertRaises(ValueError):L.outcomes(z)

    def test_priority_exhaustive_world_regression(self):
        for seed in range(8):
            z=[((j+seed)*(j+17*seed))%37 if (j+seed)%4 else None for j in range(144)]
            reached=L.outcomes(z)
            for i in range(144):
                if z[i]is None:continue
                other=L.blocker(z,i)
                self.assertEqual(i in reached,other is None)
                if other is not None:
                    self.assertIn(K.DOM[other],K.implied(K.DOM[i]))
                    self.assertGreater((z[other],-other),(z[i],-i))
            for x in list(permutations(range(1,11),3))+list(L.basis()):
                winner=max((i for i,p in enumerate(K.PLANS)if z[i]is not None and K.exact(p,x)is not None),key=z.__getitem__,default=None)
                self.assertIn(winner,reached)
                if x in L.basis() and winner is not None and K.DOM[winner]==K.UNIQUE[L.basis().index(x)]:self.assertEqual(reached[winner],x)

if __name__=='__main__':unittest.main()
