import unittest
from fractions import Fraction as Q

from affine_slice import Write
from affine_parameters import Assignment,reduce_query
from affine_parameters_probe import panel,witness


class AffineParameterTest(unittest.TestCase):
    def test_against_forward_basis(self):
        for mode in ('shared','independent','bounded','mixed'):
            for v,w,q,bounds in panel(671127,mode,30):
                result=reduce_query(v,w,q,bounds)
                self.assertEqual(((result.minimum,result.maximum),result.dependencies),witness(v,w,q,bounds))

    def test_negative_coefficient_reverses_one_sided_range(self):
        result=reduce_query((3,), (Assignment(Write(0,((0,1),)),(('a',-2),)),),
                            0,{'a':(Q(2),None)})
        self.assertEqual((result.minimum,result.maximum),(None,Q(-1)))

    def test_wrong_schema_is_never_a_noop(self):
        with self.assertRaises(ValueError):
            reduce_query((0,), (Assignment(Write(0,()),(('a',1),)),),0,{})
