import json
from pathlib import Path
import unittest

import torch

from train_table_comparison_factor import Compare,FIT,assemble,draw
from train_table_role_position import Locate,freeze_panels,related,role_positions


class RolePositionTest(unittest.TestCase):
    def test_pointer_equivalence_under_identical_weights(self):
        torch.manual_seed(831)
        old=Compare("factor")
        m=Locate()
        m.load_state_dict(old.state_dict())
        raw=draw(123,8,4,3,False,FIT)
        r,c,x,q,y,p,d=assemble(related(raw,["left","right"]*4))
        e,roles,op=old(r,c,x,q)
        s,pred,z,_=m.fit_forward(r,c,x,q)
        self.assertTrue(torch.equal(e,s))
        self.assertTrue(torch.equal(op,z))
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(roles,pred)))

    def test_target_slots_unchanged_when_semantic_row_roles_swap(self):
        raw=draw(913,8,4,3,False,FIT)
        fixed=related(raw,["left","right"]*4)
        pos=role_positions(raw[-1])
        i=torch.arange(len(pos))
        for swapped in (False,True):
            r,c,x,q,y,p,d=assemble(fixed,swap_q=swapped)
            self.assertTrue(torch.equal(q[i,pos[:,0]],r[i,p[:,0]]))
            self.assertTrue(torch.equal(q[i,pos[:,1]],r[i,p[:,1]]))
            self.assertTrue(torch.equal(q[i,pos[:,2]],c[i,p[:,2]]))

    def test_original_data_seals(self):
        expected=json.loads((Path(__file__).resolve().parents[1]/"reports/neural-table-role-position-seal.json").read_text())
        self.assertEqual(expected,{k:v[-1] for k,v in freeze_panels().items()})
