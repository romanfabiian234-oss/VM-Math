import unittest

import numpy as np
import torch

from audit_learned_scaled_gauss import packed,reference,records
from experimental_scaled_gauss import encode_rows,format_output
from scaled_pivot_controller import cell_scan
from train_scaled_pivot_controller import pivot


class TestScaledGaussExperiment(unittest.TestCase):
    def test_recurrent_compilation_executes_integer_and_boolean_flags(self):
        table=np.zeros((2,)*4,dtype=int);table[0,0,1,:]=1;table[1,0,1,1]=1
        self.assertEqual(cell_scan([True,False,True],[False,False,True],table),2)
        self.assertEqual(cell_scan([1,0,1],[0,0,1],table),2)
        self.assertEqual(cell_scan([False,False],[False,False],table),-1)
        with self.assertRaises(ValueError):cell_scan([256,1],[0,0],table)
        with self.assertRaises(ValueError):cell_scan([0,0],[1,0],table)

    def test_synthetic_families_retain_intended_dimension_and_status(self):
        d,_=records(None)
        self.assertEqual(len(d),75)
        for g,m in d:
            x=reference(m)
            self.assertEqual(x[0],g.split(":")[-1])
            self.assertEqual(packed(m)[1].shape,(len(m),len(m)+1,24))

    def test_input_contract_and_no_hidden_integer_evaluation(self):
        s,n,d=encode_rows([[1,0,"9/7"],[0,1,-11]],8)
        self.assertEqual(tuple(n.shape),(2,3,8))
        self.assertEqual(s[1,2],1)
        self.assertEqual(d[0,2,-3:].tolist(),[1,1,1])
        for bad in (True,"2*3",3.0,"12/0",256):
            with self.assertRaises(ValueError):encode_rows([[1,0,bad],[0,1,0]],8)

    def test_scaled_affine_program_offsets_are_ordered(self):
        from learned_scaled_gauss_raw import programs
        p=programs(7)
        self.assertEqual(p[0][-1],(0,6,13))
        self.assertEqual(p[1][0],(1,0,7))
        self.assertEqual(p[4][3],(3,3,13))
        self.assertTrue(all(len(a)==7 for a in p))

    def test_actual_raw_entrypoint_uses_learned_stack_and_reports_exact_proof(self):
        from pathlib import Path
        from experimental_scaled_gauss_raw import demo
        root=Path(__file__).resolve().parents[1]/"checkpoints"
        # Artifact creation happens in the queue; this is required in a
        # published checkout, not a silently skipped missing-weight case.
        r=demo(["w+x=3","x=2","y+z=7","z=4"],"wxyz",37,root,24,True)
        self.assertEqual(r["solution"],{"w":"1","x":"2","y":"3","z":"4"})
        self.assertEqual(r["side_graphs"],8)
        self.assertEqual(r["status"],"unique")
        self.assertEqual(r["rank"],4)
        self.assertTrue(r["steps"])
