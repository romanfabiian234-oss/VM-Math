"""Independent direct-execution regression checks for fixed-score unit orbits."""
import unittest
from itertools import product
from math import gcd
import d12xar_orbit_chart as C

def reference(p,x):
    i,j,k,u,v=p
    def calc(x,y,o):
        if o==0:return x+y
        if o==1:return x-y
        if o==2:return x*y
        if y!=0 and x%y==0:return x//y
    h=calc(x[i],x[j],u)
    if h is None:return
    if v>=4:return calc(x[k],h,1 if v==4 else 3)
    return calc(h,x[k],v)

class Chart(unittest.TestCase):
    def test_grid(self):
        for a,b,c in product(range(1,8),repeat=3):
            q=C.partition(a,b,c)
            keys={(z.singleton,z.t if z.singleton else z.divisor):z for z in q.cells}
            self.assertEqual(len(keys),len(q.cells))
            for t in (*range(1,23),101,100000000003):
                cell=keys[(t in q.special,t if t in q.special else gcd(a,t))]
                x=(a,q.r*t,q.s*t)
                self.assertEqual(len(set(x))==3,cell.distinct)
                self.assertLessEqual(cell.t,t)
                for i,p in enumerate(C.PATHS):
                    n=reference(p,x)
                    legal=q.domains[i].contains(t)
                    eq=q.correct_value(i,t)
                    if legal!=(n is not None)or eq!=(n is not None and n*q.s==a*q.r):self.fail((p,x,i,n))
                    if legal!=q.domains[i].contains(cell.t)or eq!=q.correct_value(i,cell.t):self.fail((p,x,cell))
    def test_caps_and_first_ties(self):
        for x in [(5,6,2),(7,4,4),(8,1,2),(2,3,6),(61,5,12),(6,5,3)]:
            q=C.partition(*x);scores=[(i*7)%5 for i in range(144)]
            for cap in (2,12,79,211):
                for distinct in (True,False):
                    seen=set()
                    for z,w,ok in q.rows(scores,cap=cap,distinct=distinct):
                        for t in range(1,cap+1):
                            xx=q.display(t)
                            if max(xx)>cap or (distinct and len(set(xx))<3):continue
                            if z.singleton and z.t!=t:continue
                            if not z.singleton and (t in q.special or gcd(t,q.a)!=z.divisor):continue
                            self.assertNotIn(t,seen);seen.add(t)
                            vals=[reference(p,xx)for p in C.PATHS]
                            w0=max((i for i,n in enumerate(vals)if n is not None),key=scores.__getitem__)
                            self.assertEqual(w,w0)
                            self.assertEqual(ok,vals[w0]*q.s==q.a*q.r)
                    self.assertEqual(seen,{t for t in range(1,cap+1)if max(q.display(t))<=cap and (not distinct or len(set(q.display(t)))==3)})
    def test_invalid_or_disabled(self):
        q=C.partition(6,5,3)
        self.assertTrue(all(w is None and not v for c,w,v in q.rows([None]*144)))
        self.assertTrue(all(w is None for c,w,v in C.partition(1,2,3,()).rows([])))
        for bad in [0,-1,True,1.0,1000000,None]:
            with self.assertRaises(ValueError):C.partition(bad,2,3)
        for z in [float('nan'),float('inf'),True,'x']:
            with self.assertRaises(ValueError):q.rows([z]*144)
        with self.assertRaises(ValueError):C.partition(1,2,3,[(0,0,2,1,3)])
        with self.assertRaises(ValueError):q.rows([0]*143)
    def test_poles_and_reciprocal_collision(self):
        q=C.partition(6,2,3,((1,0,2,1,5),))
        self.assertIsNone(q.winner((0,),3)) # 9/(6-6)
        self.assertIsNotNone(q.winner((0,),2)) # 6/(4-6)
        z=C.partition(6,3,3,((1,2,0,1,5),))
        self.assertTrue(all(w is None for c,w,v in z.rows([0])))
        self.assertFalse(z.rows([0],distinct=True))
        # c/(a*b) and a*b/c agree on this ratio orbit, not as maps.
        q=C.partition(2,3,6,((0,1,2,2,3),(0,1,2,2,5)))
        self.assertEqual(q.equal,(None,None))
        self.assertTrue(all(q.correct_value(i,c.t)for i in (0,1)for c in q.cells))
        self.assertNotEqual(reference(q.plans[0],(4,3,6)),reference(q.plans[1],(4,3,6)))
    def test_unbounded_exception_not_truncated(self):
        # t / (t-999999) is legal at 1999998, outside the text/runtime cap.
        q=C.partition(999999,1,1,((1,0,2,1,5),))
        self.assertTrue(q.domains[0].contains(1999998))
        self.assertIn(1999998,q.special)
        self.assertFalse(any(z.t==1999998 for z,_,_ in q.rows([0],cap=999999)))
if __name__=='__main__':unittest.main()
