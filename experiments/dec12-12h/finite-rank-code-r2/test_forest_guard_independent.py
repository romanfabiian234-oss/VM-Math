"""Run: python -B -m unittest -v test_forest_guard_independent.py

Requires only Python stdlib and d12xar_forest_guard.py/d12xar_forest.py.
The independent reference cases were frozen before implementation review.
No raw questions, model data, corpus rows, or inference are involved.
"""
import unittest
from itertools import product
import forest_guard_independent_cases as P
import d12xar_forest_guard as G
class ForestGuardIndependentTests(unittest.TestCase):
    def compare(self,f,x,d,p):
        try:expected=P.reference(f,x,d,p)
        except ValueError:
            with self.assertRaises(ValueError):G.evaluate(f,x,d,profile=p)
        else:
            actual=G.evaluate(f,x,d,profile=p)
            self.assertEqual(actual,expected)
            self.assertTrue(actual is None or type(actual)is int)
    def test_all_216_coefficient_domains(self):
        valid=invalid=0
        for f in P.families():
            try:P.reference(f,(3,6,9),1,'signed')
            except ValueError:
                invalid+=1
                with self.assertRaises(ValueError):G.coefficients(f)
            else:
                valid+=1
                coeff=tuple(P.reference(f,tuple(int(i==j)for i in range(3)),1,'signed')for j in range(3))
                self.assertEqual(G.coefficients(f),coeff)
                self.assertEqual(G.coefficients([list(z)for z in f]),coeff)
        self.assertEqual((valid,invalid),(49,167))
    def test_162000_domain_definedness_calls(self):
        n=0
        for f in P.families():
            for x in product(range(-2,3),repeat=3):
                for d in (1,3):
                    for p in ('signed','counts','positive'):
                        self.compare(f,x,d,p);n+=1
        self.assertEqual(n,162000)
    def test_47_malformed_cases(self):
        n=0
        for label,f,x,d,p in P.malformed():
            self.compare(f,x,d,p);n+=1
        self.assertEqual(n,47)
    def test_30_profile_boundaries(self):
        f=((0,1),(0,-1),(1,-1));n=0
        for x in ((1,3,6),(10,3,2),(0,0,0),(-1,0,0),(10,-3,2)):
            for d in (1,3):
                for p in ('signed','counts','positive'):
                    self.compare(f,x,d,p);n+=1
        self.assertEqual(n,30)
    def test_98_builtin_list_value_transports(self):
        n=0
        for f in P.families():
            try:P.reference(f,(9,3,2),1,'signed')
            except ValueError:continue
            for d in (1,3):
                self.compare([list(e)for e in f],[9,3,2],d,'signed');n+=1
        self.assertEqual(n,98)
if __name__=='__main__':unittest.main()
