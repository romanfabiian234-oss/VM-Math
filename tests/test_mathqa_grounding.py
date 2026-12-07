from collections import Counter
import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from mathqa_grounding import assign, remap, role_windows, skeleton
from mathqa_verified import compile_program, numbers


@unittest.skipIf(torch is None, "optional CPU torch dependency")
class GroundingTest(unittest.TestCase):
    def test_unique_cross_role_remapping(self):
        source = [Counter(cost=2), Counter(quantity=3), Counter(discount=5)]
        target = [source[2], source[0], source[1]]
        self.assertEqual(assign(source,target),(1,2,0))
        _, code = compile_program("subtract(n0,n2)|multiply(#0,n1)",numbers("50, 2, 5"))
        self.assertEqual(remap(code,assign(source,target)),"subtract(n1,n0)|multiply(#0,n2)")

    def test_empty_roles_keep_order(self):
        self.assertEqual(assign([Counter(),Counter()],[Counter(),Counter()]),(0,1))
        self.assertEqual(assign([Counter(),Counter()],[]),(0,1))
        self.assertEqual(len(role_windows("Cost 50, after 5 dollars off.")),2)

    def test_skeleton_removes_ref_identity_but_preserves_register_graph(self):
        _, a = compile_program("subtract(n1,n0)|multiply(#0,const_1)",numbers("5, 50"))
        _, b = compile_program("subtract(n0,n1)|multiply(#0,const_2)",numbers("50, 5"))
        _, c = compile_program("subtract(n0,n1)|multiply(#0,n2)",numbers("50, 5, 2"))
        self.assertEqual(skeleton(a),skeleton(b))
        self.assertNotEqual(skeleton(a),skeleton(c))
