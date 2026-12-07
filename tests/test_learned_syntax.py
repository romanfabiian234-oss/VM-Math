import unittest
from learned_syntax import choices,generation,program,row,train,Unsupported
from expression_eval import parse

class SyntaxRankerTest(unittest.TestCase):
    def test_train_small_and_recover_tree(self):
        w,_=train(generation(17,100,(2,3)),"scope",1)
        self.assertEqual(program("2*(3+4)-5",w,"scope"),parse("2*(3+4)-5"))
        self.assertEqual(len(row("(2+3)*(4+5)","scope")),0)
        with self.assertRaises(Unsupported):
            program("(2+3",w,"scope")

    def test_nested_operators_omitted_only_by_mask(self):
        ts=list("2+(3*4)")
        self.assertEqual([i for i,_ in choices(ts,"flat")],[1,4])
        self.assertEqual([i for i,_ in choices(ts,"scope")],[1])
