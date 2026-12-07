import unittest
from fractions import Fraction as Q

from demo_operators import extract,infer
from demo_operators_probe import scenario,reference


class DemoOperatorsTest(unittest.TestCase):
    def test_crosscheck_closed_reference(self):
        for k in ('identified','ambiguous','invariant','contradictory','unconstrained'):
            for v,p,q,d in scenario(824619,k,24):
                a=infer(v,p,q,d)
                self.assertEqual((a.status,a.values),reference(v,p,q,d))

    def test_target_can_be_unique_without_operator_identity(self):
        d={'foo':((2,1,2),)}
        self.assertEqual(set(extract(d['foo'])),{'multiply','divide'})
        a=infer((5,),((0,0,'foo',1),),0,d)
        self.assertEqual((a.status,a.values),('proved',{Q(5)}))
