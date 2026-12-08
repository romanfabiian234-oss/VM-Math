import json
from unittest import TestCase

from expression_eval import Unsupported
from vm_math_affine_neural_expression import normal_form,run as expression,scheduled
from vm_math_affine_neural_equation import run as equation, equation_program
from vm_math_affine_neural_expression import parser_for


class LearnedCompositionTests(TestCase):
    def test_lexical_bounds_and_variable_placeholder(self):
        self.assertEqual(normal_form(" 2 * (3 + 4) "), "2*(3+4)")
        self.assertEqual(normal_form("x+30",variable=True),"31+30")
        for s in ("2 3","02+4","x+1","3*+4","3(4)","(3)+","2<=3","3\x004","31+1"):
            with self.subTest(s=s),self.assertRaises(Unsupported):normal_form(s)
        with self.assertRaises(Unsupported):equation_program("x+31=1",parser_for())
        with self.assertRaises(Unsupported):equation_program("1+2=3",parser_for())

    def test_expression_batched_order_and_undefined(self):
        x=[" 30*30+2 ","1/(3-3)","2-5","2**4"]
        result=expression(37,7,json.dumps(x).encode(),1)["results"]
        self.assertEqual([r["status"] for r in result],["defined","undefined","defined","invalid"])
        self.assertEqual((result[0]["value"],result[2]["value"]),(3,28))

    def test_shared_schedule(self):
        p=[("number","3"),("number","2"),("binary","+")]
        a,x,r=scheduled([p,p],False)
        b,y,s=scheduled([p,p],True)
        self.assertEqual([sum(len(v) for v in d.values()) for d in (x,y)],[2,1])
        self.assertEqual(s,[2,2])

    def test_equation_exhaustive_root_classification(self):
        z=equation(b'["x+1=0","x*x=4","x/0=1","x/x=1"]',37,7,1)["results"]
        self.assertEqual(z[0],{"status":"unique","roots":[30],"excluded":[]})
        self.assertEqual(z[1],{"status":"multiple","roots":[2,29],"excluded":[]})
        self.assertEqual(z[2],{"status":"undefined","roots":[],"excluded":list(range(31))})
        self.assertEqual(z[3],{"status":"multiple","roots":list(range(1,31)),"excluded":[0]})
