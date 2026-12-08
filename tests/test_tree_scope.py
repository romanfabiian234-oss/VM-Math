import unittest

from audit_tree_scope import NotTree,to_tree,tree_depth
from train_constant_planner import CORE


class TreeScopeTest(unittest.TestCase):
    def test_true_rule_tree_with_literal_aliases(self):
        t=to_tree([(0,(0,3),(1,)),(1,(CORE,),(2,))],4)
        self.assertEqual(t,("operator",1,("operator",0,("number",(0,3)),("number",(1,))),("number",(2,))))
        self.assertEqual(tree_depth(t),2)

    def test_graph_and_mixed_aliases_never_silently_collapse(self):
        for steps,reason in (
                ([(0,(0,),(1,)),(1,(CORE,),(CORE,))],"shared_register"),
                ([(0,(0,),(1,)),(1,(CORE,0),(1,))],"ambiguous_literal"),
                ([(0,(0,),(1,)),(1,(0,),(1,))],"unused_steps"),
                ([(0,(CORE,),(1,))],"outside_explicit")):
            with self.subTest(reason=reason), self.assertRaisesRegex(NotTree,reason):
                to_tree(steps,2)
