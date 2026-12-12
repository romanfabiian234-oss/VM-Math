from itertools import product
import unittest
import d12xar_stack_compile as C

def target(l,r,o):return (l+r,l-r,l*r)[o-7]%7
ROWS=[[10 if target(a,b,o)==k else 0 for k in range(7)]for o,a,b in product(range(7,10),range(7),range(7))]
class TestCompiled(unittest.TestCase):
    def test_exhaustive(self):
        net,status=C.compile_logits(ROWS)
        self.assertEqual(net.verify(target),147)
        self.assertGreater(status['safe_soft_operations'],1800)
        self.assertLess(status['safe_soft_operations'],1836)
        damaged=bytes([(net.values[0]+1)%7])+net.values[1:]
        with self.assertRaises(ValueError):C.Compiled(damaged).verify(target)
    def test_orientation(self):
        net,_=C.compile_logits(ROWS)
        self.assertEqual(net.execute((5,4,2,9,8)),(5-4*2)%7)
        self.assertEqual(net.execute((5,4,8,2,9)),((5-4)*2)%7)
        self.assertEqual(net.execute((0,)),0)
        self.assertEqual(net.execute((3,)+(1,7)*10000),(3+10000)%7)
    def test_refusal(self):
        net,_=C.compile_logits(ROWS)
        for x in [(),(3,2),(7,2,3),(1,7),(True,),(-1,),(10,),('1',),None]:
            with self.assertRaises(ValueError):net.execute(x)
        for z in [0,False,None,float('nan'),float('inf')]:
            with self.assertRaises(ValueError):C.compile_logits([[z]*7]+ROWS[1:])
        with self.assertRaises(ValueError):C.Compiled(bytes([7])*147)
if __name__=='__main__':unittest.main()
