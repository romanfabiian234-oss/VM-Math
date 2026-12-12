"""Fixed stage and requested-target boundary controls, no corpus."""
import unittest
import d12xar_stage_obligation as C

class Stage(unittest.TestCase):
    # Meet the same signed target via withdrawal-first vs credit-first.
    early=(0,1,2,1,0);late=(0,2,1,0,1)
    def ev(self,p,x,goal='final',profile='stock',**kw):
        return C.evaluate(p,x,goal=goal,profile=profile,**kw)
    def test_intermediate_overdraft(self):
        for mode in ('signed','balance'):
            self.assertEqual([self.ev(p,(2,5,6),profile=mode).value for p in (self.early,self.late)],[3,3])
        self.assertEqual(self.ev(self.early,(2,5,6)).status,'first_guard')
        self.assertEqual(self.ev(self.late,(2,5,6),'trace').value,(8,3))
        self.assertEqual(self.ev(self.early,(2,5,6),'first','balance').value,-3)
    def test_exact_equality(self):
        self.assertEqual(self.ev(self.early,(5,5,6),'trace').value,(0,6))
        self.assertEqual(self.ev(self.early,(5,5,6),'trace','reserve').status,'first_guard')
        self.assertEqual(self.ev(self.early,(5,5,0)).value,0)
    def test_prefix(self):
        for k in (0,None,-1):
            p=(0,1,2,3,3)
            self.assertEqual(self.ev(p,(4,2,k),'first').value,2)
            self.assertIsNone(self.ev(p,(4,2,k)).value)
        self.assertEqual(self.ev(p,(3,2,1),'first').status,'first_undefined')
        self.assertEqual(self.ev(p,(3,None,1),'first').status,'missing_input')
        self.assertEqual(self.ev(p,(4,2,0),'trace').status,'final_undefined')
    def test_reverse(self):
        p=(0,1,2,3,3);q=(1,2,0,2,5)
        self.assertEqual(self.ev(p,(0,2,3),'trace').value,(0,0))
        self.assertEqual(self.ev(q,(0,2,3),'trace').value,(6,0))
        self.assertEqual(self.ev(p,(0,2,3),profile='reserve').status,'first_guard')
        self.assertEqual(self.ev(q,(0,2,3),profile='reserve').value,0)
        self.assertEqual(self.ev(q,(0,0,3)).status,'final_undefined')
    def test_pin(self):
        x=(9,6,4)
        self.assertEqual(self.ev(self.early,x,observed_first=3).value,7)
        self.assertEqual(self.ev(self.late,x,observed_first=3).status,'observation_conflict')
        self.assertEqual(self.ev(self.late,x,required_path=self.early).status,'order_conflict')
        self.assertEqual(self.ev(None,x,required_path=self.early).status,'missing_plan')
        self.assertEqual(C.compare(None,self.early,goal='final',profile='stock'),('unresolved',None))
    def test_priorities(self):
        p=(0,1,2,1,1);q=(1,2,0,0,4)
        self.assertEqual(C.compare(p,q,goal='final',profile='stock'),('equal',None))
        self.assertEqual(C.compare(p,q,goal='final',profile='reserve')[0],'different')
        x=(1,2,5)
        self.assertEqual(self.ev(p,x).status,'first_guard')
        self.assertEqual(self.ev(q,x).status,'final_guard')
        self.assertEqual(self.ev(q,x,profile='signed').value,-6)
    def test_types(self):
        for v in (True,1.0,'3'):
            self.assertRaises(ValueError,self.ev,self.early,(v,1,2))
            self.assertRaises(ValueError,self.ev,self.early,(1,1,2),observed_first=v)
        for p in ((0,1,2,False,0),(0,0,1,0,0),[0,1,2,1,0]):
            self.assertRaises(ValueError,self.ev,p,(1,1,2))
        self.assertRaises(ValueError,self.ev,self.early,(1,1,2),profile='auto')
        self.assertRaises(ValueError,self.ev,self.early,(1,1,2),goal='last_written')

if __name__=='__main__':unittest.main()
