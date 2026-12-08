from pathlib import Path
import unittest

from audit_adaptive_rational_input import load_stack
from experimental_neural_radical_interval import pack_bound
from learned_radical_crossfield import compare_crossfields
from learned_radical_field import RadicalField


class NeuralRadicalCrossfieldTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=Path(__file__).resolve().parents[1]/"checkpoints"
        _,cls.b,cls.ar,*_=load_stack(p,37)

    def pair(self,p,q,d,w=24):
        vals=[pack_bound(x,w) for x in (p,q,d)]
        return tuple(vals[:2]),RadicalField(vals[2],self.b,self.ar,fast=True)

    def test_equivalent_scaled_radicals_compare_equal(self):
        a,d=self.pair("0","2","2")
        b,e=self.pair("0","1","8")
        k=compare_crossfields(a,d,b,e)
        self.assertEqual((k["status"],k["sign"]),("ok",0))

    def test_reverse_pair_has_opposite_exact_sign(self):
        a,d=self.pair("1","1","2")
        b,e=self.pair("0","1","7")
        for left,ld,right,rd,want in ((a,d,b,e,-1),(b,e,a,d,1)):
            k=compare_crossfields(left,ld,right,rd)
            self.assertEqual((k["status"],k["sign"]),("ok",want))

    def test_mixed_machine_width_refuses_without_sign(self):
        a,d=self.pair("1","1","2")
        b,e=self.pair("0","1","7",30)
        k=compare_crossfields(a,d,b,e)
        self.assertEqual((k["status"],k["sign"]),("refused",None))
