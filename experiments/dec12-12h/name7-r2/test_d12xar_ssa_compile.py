import unittest
from fractions import Fraction as Q
import d12xar_ssa_compile as C
class NameCheck(unittest.TestCase):
 def setUp(self):
    self.t=[[[ (a-b)%7 for b in range(7)]for a in range(7)]for _ in range(9)]
    self.s=[[[10*int(y==v)for y in range(7)]for row in op for v in row]for op in self.t]
    self.r=[(0,0,11)]*9
    self.args=[self.s,self.r,10,[0,-1,2],self.t,[2]*9]
    self.word=(((6,6),(7,3),(9,2)),((10,7,(6,7,9)),(11,7,(6,10,7))))
 def test_positive(self):
    code,bound=C.identify(*self.args)
    y,e=C.execute(code,self.word,bound)
    self.assertEqual(y,5);self.assertLess(e,Q(1,2))
    self.assertNotEqual(C.dilution(code,bound)['hard'],C.dilution(code,bound)['soft'])
 def test_invalid(self):
    for x in (False,2,1,float('inf')):
        args=self.args.copy();args[2]=x
        with self.assertRaises(ValueError):C.identify(*args)
    self.r[0]=(0,11,11)
    with self.assertRaises(ValueError):C.identify(*self.args)
 def test_parser(self):
    code,bound=C.identify(*self.args);ini,steps=self.word
    for word in [(ini+((7,3),),steps),(ini,((6,7,(6,7,9)),)),(ini,((10,7,(6,9,9)),)),(ini,((10,7,(6,7,10)),)),(ini,())]:
        with self.assertRaises(ValueError):C.execute(code,word)
if __name__=='__main__':unittest.main()
