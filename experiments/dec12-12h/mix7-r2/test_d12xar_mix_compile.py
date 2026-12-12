import unittest
import d12xar_mix_compile as C
class Test(unittest.TestCase):
 def setUp(self):
    self.T=[[[ (i+j)%7 for j in range(7)]for i in range(7)]for _ in range(6)]
    self.T[1]=[[(i-j)%7 for j in range(7)]for i in range(7)]
    self.raw=[[[12*int(k==t)for k in range(7)]for r in a for t in r] for a in self.T]
    self.ab=[(9,-2),(-8,-1)]+[(10,-1)]*4;self.rules='LFLLLL'
 def test_bounds(self):
    payload,e,d,n=C.certify(self.raw,self.ab,self.T,self.rules)
    self.assertEqual(len(payload),300)
    self.assertLess(2*C.error_bound(e,d,n),1)
    self.assertGreaterEqual(2*C.error_bound(e,d,n+1),1)
    self.assertEqual(C.execute(payload,[4,3,6,8,8]),5)
    self.assertEqual(C.execute(payload,[4,3,6,7,8]),2)
    self.assertEqual(C.execute(payload,[5]),5)
 def test_policy_refusals(self):
    for z in [(0,-1),(10,10),(-4,0),(float('nan'),0),(True,0)]:
        with self.assertRaises(ValueError):C.certify(self.raw,[z]+self.ab[1:],self.T,self.rules)
    for bad in [12,15,float('inf')]:
        self.raw[0][0][1]=bad
        with self.assertRaises(ValueError):C.certify(self.raw,self.ab,self.T,self.rules)
 def test_bad_grammar(self):
    payload=C.certify(self.raw,self.ab,self.T,self.rules)[0]
    for word in [[],(0,),(0,0),(7,),[False,0,7],[0.,0,7],[1,2,13],[4,7,2],[1,2,7,7,0]]:
        if word==(0,):self.assertEqual(C.execute(payload,word),0);continue
        with self.assertRaises(ValueError):C.execute(payload,word)
    for bad in [payload[:-1],payload+b'x',bytes([7])+payload[1:],payload[:-1]+bytes([2])]:
        with self.assertRaises(ValueError):C.execute(bad,[1,2,7])
if __name__=='__main__':unittest.main()
