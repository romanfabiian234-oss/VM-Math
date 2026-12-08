from fractions import Fraction
from pathlib import Path
import unittest

from audit_adaptive_rational_input import load_stack
from audit_inverse_policy import encoded_value, pack, runtime, target_routes, true_intermediates
from vm_inverse_data import BAD, cases


class InverseCompositionTest(unittest.TestCase):
    def test_gold_transform_and_learned_register_agree(self):
        p=((3,1,Fraction(6)),(1,1,Fraction(3)))
        self.assertEqual(target_routes(p),[5,2])
        self.assertEqual(true_intermediates(Fraction(2),p,[5,2]),[3,0])
        _,b,ar,*_=load_stack(Path(__file__).resolve().parents[1]/"checkpoints",37)
        s,n,d,status,_,_=runtime(pack(Fraction(2),p),[5,2],b,ar)
        self.assertEqual(status[0],1)
        self.assertEqual(encoded_value(s[0],n[0],d[0]),0)

    def test_held_adjacent_orientations_are_not_in_train(self):
        adj=lambda p: any(pair in BAD for pair in zip(p,p[1:]))
        tokens=lambda p: [op*2+side for op,side,k in p]
        train,held=cases("train"),cases("held")
        self.assertFalse(any(adj(tokens(path)) for _,_,rhs,path,sol in train))
        cases0=[u for u in held if "unseen_order" in u[1]]
        self.assertEqual(len(cases0),128)
        self.assertTrue(all(adj(tokens(path)) for _,_,rhs,path,sol in cases0))

    def test_held_independent_inverse_values(self):
        for _,_,rhs,path,sol in cases("held"):
            self.assertEqual(true_intermediates(rhs,path,target_routes(path))[-1],sol)

    def test_deep_seal_commutes_with_equation_side_swap(self):
        import json
        from audit_inverse_deep import digest, panels
        data,_,seals=panels()
        root=Path(__file__).resolve().parents[1]
        saved=json.loads((root/"reports/neural-inverse-deep-seal.json").read_text())
        self.assertEqual(digest(seals),digest(saved))
        positives=[q for q in data if q["status"]=="unique"]
        self.assertEqual(len(positives),32)
        for a,b in zip(positives[::2],positives[1::2],strict=True):
            self.assertEqual(a["parent"],b["parent"])
            self.assertEqual(a["answer"],b["answer"])
            self.assertNotEqual(a["equation"],b["equation"])
