import unittest
from dataclasses import replace
from pronto_certificate import build,check


class ProofCheckTest(unittest.TestCase):
    def test_conflict_explanation(self):
        c=tuple(map(frozenset,[(1,),(-1,2),(-2,)]))
        d=build(c,2)
        self.assertFalse(d.satisfied)
        self.assertTrue(check(c,2,d))
        self.assertFalse(check(c,2,replace(d,tree=('conflict',0))))
        self.assertFalse(check(c,2,replace(d,tree=('unit',-1,0,d.tree))))

    def test_branch_tree_required(self):
        c=tuple(map(frozenset,[(1,2),(1,-2),(-1,2),(-1,-2)]))
        d=build(c,2)
        self.assertTrue(check(c,2,d))
        self.assertEqual(d.tree[0],'branch')
        self.assertFalse(check(c,2,replace(d,tree=d.tree[:-1])))

    def test_sat_witness(self):
        c=tuple(map(frozenset,[(1,2),(-2,)]))
        a=build(c,2)
        self.assertTrue(check(c,2,a))
        self.assertFalse(check(c,2,replace(a,model=frozenset((-1,-2)))))

    def test_core_removes_irrelevant_premise(self):
        from pronto_conflicts import minimal_clause_core
        a=tuple(map(frozenset,[(1,),(-1,),(-2,2),(3,)]))
        self.assertEqual(set(minimal_clause_core(a)),{frozenset((1,)),frozenset((-1,))})
