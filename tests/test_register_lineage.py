import unittest
from audit_register_lineage import lineage
from train_constant_planner import CORE


class LineageTests(unittest.TestCase):


    def test_commutative_same_slot_and_different_physical_leaves(self):
        gold=[(0,(0,),(1,)),(2,(CORE,),(2,))]
        pred=[(0,1,0),(2,CORE,2)]
        assert list(lineage(pred,gold,4,0))[-1]==(True,False,True)
        pred=[(0,1,3),(2,CORE,2)]
        assert list(lineage(pred,gold,4,0))[-1]==(False,False,True)


    def test_reordered_computation_allows_unique_remap_but_not_numeric_alias(self):
        gold=[(0,(0,),(1,)),(2,(2,),(3,)),(1,(CORE,),(CORE+1,))]
        pred=[(2,2,3),(0,1,0),(1,CORE,CORE+1)]
        assert list(lineage(pred,gold,4,0))[-1]==(False,True,True)
        pred=[(2,2,3),(0,1,2),(1,CORE,CORE+1)]
        assert list(lineage(pred,gold,4,0))[-1]==(False,False,True)


    def test_no_remap_on_post_stop_or_duplicate_alternate_registers(self):
        gold=[(0,(0,),(1,)),(2,(2,),(3,)),(1,(CORE,),(0,)),(1,(CORE,),(0,))]
        pred=[(2,2,3),(0,1,0),(0,0,1),(1,CORE,0)]
        assert list(lineage(pred,gold,4,0))[-1]==(False,False,True)
        pred=[(2,2,3),(4,0,0),(0,0,1),(1,CORE,0)]
        assert list(lineage(pred,gold,4,0))[-1]==(False,False,False)

    def test_portable_totals_restore_and_reject_conflict(self):
        from train_reachable_pointer import resume_totals
        a={"step":100,"history":[dict(step=100,stale_register_targets=8,all_register_targets=12)]}
        self.assertEqual(resume_totals(a),[8,12])
        with self.assertRaises(ValueError):
            resume_totals(dict(a,totals=[7,12]))
