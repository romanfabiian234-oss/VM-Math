import unittest
from ordered_objects import solve,permute

class OrderedObjectsTest(unittest.TestCase):
    def test_global_support_excludes_dead_ends(self):
        w,r,_=solve(4,[(0,1),(1,2)],[(2,2)])
        self.assertEqual((w,r),(1,[{0},{1},{2},{3}]))
        self.assertEqual((w,r),permute(4,[(0,1),(1,2)],[(2,2)]))

    def test_multiple_orders_and_conflicts(self):
        w,r,_=solve(3,[],[(2,2)])
        self.assertEqual((w,r),(2,[{0,1},{0,1},{2}]))
        self.assertEqual(solve(3,[(0,1),(1,0)],[])[0],0)
        self.assertEqual(solve(3,[],[(0,0),(1,0)])[0],0)
