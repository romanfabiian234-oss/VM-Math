import math,pickle,random,unittest
from itertools import permutations
import d12xar_guard_rank_v2 as C
K=C.K
def direct(x,z):
    live=[(z[i],-i,v)for i,p in enumerate(K.PLANS)if(v:=K.exact(p,x))is not None]
    live.sort(reverse=True);a,b=live[:2]
    return ('dense',True)if a[0]-b[0]<=C.EPS else((K.PLANS[-a[1]],a[2]),False)
def compiled(x,code):return C.guard(x,code,lambda:'dense')
class Margin(unittest.TestCase):
    def test_many(self):
        rng=random.Random(669199)
        worlds=list(permutations(range(1,8),3))+list(C.L.basis())+[(999999,999998,999997),(999999,1,2)]
        for step in range(40):
            z=[rng.uniform(-2,2)if step%3==0 else rng.choice([0.,-0.,1.e-6,6.e-6,-9.e-6,2.e-5])if step%3==1 else rng.choice([1.,1.,2.,-2.])for _ in range(144)]
            codes=[C.compile_order(z,k)for k in ('least','prefix')]
            self.assertLessEqual(len(codes[0]),124)
            for x in worlds:
                ans=direct(x,z)
                for code in codes:self.assertEqual(compiled(x,code),ans)
    def test_edges(self):
        # Third path is a true threat only when the middle one is illegal.
        x=(1,2,3)
        for lo in [0.,-C.EPS,-math.nextafter(C.EPS,0.),-math.nextafter(C.EPS,1.),-1.]:
            z=[-19.]*144;z[0]=0.;z[K.PLANS.index((0,1,2,3,0))]=0.;z[1]=lo
            for k in ('least','prefix'):
                calls=[];actual=C.guard(x,C.compile_order(z,k),lambda:calls.append(1)or'dense')
                self.assertEqual(actual,direct(x,z))
                self.assertEqual(len(calls),int(actual[1]))
        for product in ((0,1,2,2,2),(2,1,0,2,2)):
            z=[-1.e308]*144;z[K.PLANS.index(product)]=1.e308
            x=(999999,999998,999997)
            self.assertEqual(compiled(x,C.compile_order(z)),((product,math.prod(x)),False))
        self.assertEqual(compiled((1,2,3),C.compile_order([0.]*144)),('dense',True))
    def test_binding(self):
        t=('<n>','to','<n>','and','<n>');epoch=object();z=[0.]*144;z[0]=1.
        b=C.bind(epoch,t,z,magnitude_free=True)
        self.assertEqual(b.replay(epoch,t,(2,5,3),None),((K.PLANS[0],10),False))
        with self.assertRaises(TypeError):pickle.dumps(b)
        class Tuple(tuple):pass
        class Word(str):pass
        for wrong in (None,list(t),Tuple(t),tuple(map(Word,t)),(*t[:-1],1),tuple(map(str.upper,t))):
            with self.assertRaises(ValueError):b.replay(epoch,wrong,(2,5,3),None)
        for args in [(object(),t),(epoch,t+('!',))]:
            with self.assertRaises(ValueError):b.replay(*args,(2,5,3),None)
        with self.assertRaises(ValueError):C.bind(epoch,t,z,magnitude_free=False)
        for x in [(0,1,2),(1,1,2),(1,-1,2),(2,3),(1,2,3,4),(1,2,1000000),(True,2,3),(1.,2,3)]:
            with self.assertRaises(ValueError):b.replay(epoch,t,x,None)
        for v in [True,1,float('nan'),float('-inf'),float('inf')]:
            with self.assertRaises(ValueError):C.compile_order([v]*144)
if __name__=='__main__':unittest.main()
