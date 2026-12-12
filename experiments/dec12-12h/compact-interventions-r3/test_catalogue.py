import unittest
import origin_catalogue as C
class Tests(unittest.TestCase):
 def test_four_leaf_ast_count(self):self.assertEqual(len(C.trees(3)),10935)
 def test_commuting_origins_are_not_identified(self):
  a=(2,(0,0,1),2);b=(2,(0,1,0),2)
  self.assertNotEqual(a,b);self.assertEqual(C.trace_keys(a),C.trace_keys(b))
 def test_signed_values(self):self.assertEqual(C.run((1,0,1),(3,7,11)),-4)
 def test_small_base_alias(self):
  self.assertNotEqual(C.key(C.poly((2,0,0))),C.key(C.poly(1)))
  self.assertEqual(C.run((2,0,0),(2,4,16)),C.run(1,(2,4,16)))
 def test_independent_role_change(self):
  self.assertEqual(C.run((1,0,1),(3,3,5)),0)
  self.assertNotEqual(C.run((1,0,1),(4,3,5)),C.run((1,1,0),(4,3,5)))
if __name__=='__main__':unittest.main()
