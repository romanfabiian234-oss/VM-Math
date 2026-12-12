"""Constructed checks. No project data required."""
import unittest
from itertools import product
import d12xar_dimensions as D
import d12xar_dim_options as O
C=O.C
def pair_scores(q,p=0):
    return tuple(3 if i in (p,q)else None for i in range(144))
def fixed(values):return tuple((i,(v,))for i,v in enumerate(values))
class Options(unittest.TestCase):
    def test_ambiguity(self):
        x=(1,2,3);z=pair_scores(14)  # a+b+c and a*b*c
        m=O.analyze(x,z,((),))
        self.assertEqual(m.status,'may_abstain')
        self.assertEqual(set(m.winners),{0,14,None})
        self.assertIsNone(m.certain_number)
        m=O.analyze(x,z,(fixed((1,1,1,1)),fixed((1,1,1,3))))
        self.assertEqual(m.status,'ambiguous_paths')
        self.assertEqual(m.certain_number,6) # incidental on x only
        self.assertIsNone(O.analyze((2,3,4),z,(fixed((1,1,1,1)),fixed((1,1,1,3)))).certain_number)
        no=O.analyze(x,z,(fixed((0,0,0,1)),))
        self.assertEqual(no.status,'no_winner')
        self.assertTrue(no.cases[0].compatible)
    def test_correlation(self):
        z=pair_scores(14);x=(2,3,4)
        cases=(fixed((1,1,0,2)),fixed((1,0,1,2)))
        self.assertEqual(O.analyze(x,z,cases).certain_index,14)
        # Slot-wise union would mix data from different readings.
        self.assertEqual(O.analyze(x,z,(fixed((1,1,1,2)),)).status,'no_winner')
        conflict=((1,(2,)),(1,(3,)))
        c=O.analyze(x,z,(conflict,));self.assertEqual(c.status,'incompatible_readings')
        self.assertEqual(c.winners,())
        d=O.analyze(x,z,(conflict,)+cases)
        self.assertFalse(d.cases[0].compatible);self.assertEqual(d.certain_index,14)
        self.assertTrue(O.analyze(x,z,(cases[0]*2,)).cases[0].compatible)
    def test_ties_and_undefined(self):
        x=(2,1,3)
        a=O.analyze(x,pair_scores(1),((),))
        self.assertNotIn(1,a.winners);self.assertIn((1,0),a.cases[0].blocked)
        self.assertEqual(O.analyze(x,(None,)*144,((),)).status,'no_winner')
        z=tuple(9 if i==18 else 1 if i==0 else None for i in range(144))
        self.assertEqual(O.analyze((1,0,2),z,(fixed((0,0,0,0)),)).certain_index,0)
        self.assertEqual(O.analyze((1,2,2),z,(fixed((0,0,0,0)),)).certain_index,0)
        self.assertEqual(O.analyze((-2,1,0),z,(fixed((0,0,0,0)),)).certain_number,-2)
        self.assertEqual(O.analyze((0,1,0),z,(fixed((0,0,0,0)),)).certain_number,0)
    def test_affine_components(self):
        for i,p in enumerate(C.PATHS):
            for b in range(16):
                for world in [D.assignment(p),((11,-17),(3,-5),(2,0),(-1,9))]:
                    fixed_facts={k:v for k,v in enumerate(world)if b&(1<<k)}
                    known=tuple(fixed_facts.get(k)for k in range(4))
                    line=O._slice(O._ROWS[i],fixed_facts,len(world[0]))
                    self.assertEqual(line is not None,D.allows(p,known))
                    if line is not None:
                        origin,ker=line
                        self.assertTrue(D.allows(p,origin))
                        self.assertTrue(all(origin[k]==v for k,v in fixed_facts.items()))
                        self.assertTrue(all(not D._dot(c,v)for c in O._ROWS[i]for v in ker))
                        self.assertTrue(all(v[k]==0 for k in fixed_facts for v in ker))
    def test_one_unknown(self):
        # For a single free scalar and all other exponents in {-1,0,1},
        # each nonconstant equation has a root in -3..3. ±4 sample
        # nonexceptional points. Independent direct finite comparison.
        x=(-4,2,2)
        for unknown in range(4):
            for known in product((-1,0,1),repeat=3):
                ids=[i for i in range(4)if i!=unknown]
                givens={i:(k,)for i,k in zip(ids,known,strict=True)}
                z=tuple(None if i%7==unknown else (17*i+unknown)%5 for i in range(144))
                actual=O.analyze(x,z,(tuple(givens.items()),))
                expected=set()
                for v in range(-4,5):
                    w=tuple(givens.get(i,(v,))for i in range(4))
                    expected.add(max((j for j,p in enumerate(C.PATHS)if z[j]is not None and
                        C.execute(p,x)is not None and D.allows(p,w)),key=z.__getitem__,default=None))
                self.assertEqual(set(actual.winners),expected)
    def test_several_axes(self):
        x=(3,6,9);z=pair_scores(14)
        r=(((0,(1,0)),(1,(0,1))),)
        a=O.analyze(x,z,r,axes=2)
        self.assertEqual(set(a.winners),{14,None})
        for c in a.cases[0].witnesses:
            self.assertEqual(c.exponents[:2],((1,0),(0,1)))
            if c.index is not None:self.assertTrue(D.allows(C.PATHS[c.index],c.exponents))
    def test_invalid(self):
        x=(1,2,3);z=pair_scores(14)
        for wrong in [(),(True,)*144,(float('inf'),)*144,(float('nan'),)*144]:
            with self.assertRaises(ValueError):O.analyze(x,wrong,((),))
        for arg in [(),(None,),(((True,(0,)),),),(((3,(0.,)),),),(((4,(0,)),),),(((0,()),),)]:
            with self.assertRaises(ValueError):O.analyze(x,z,arg)
        with self.assertRaises(ValueError):O.analyze(x,z,((),),axes=0)
        with self.assertRaises(ValueError):O.analyze((1,2,True),z,((),))
        with self.assertRaises(ArithmeticError):O._slice(((2,0,0,0),),{},1)
if __name__=='__main__':unittest.main()
