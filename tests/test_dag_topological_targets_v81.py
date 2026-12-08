from unittest import TestCase

from vm_dag_topological_targets_v81 import equivalent_paths

r=lambda i: ('raw',i)
s=lambda i: ('step',i)
def op(k,a,b): return dict(op=k,left=a,right=b)


class TopologicalTargetTest(TestCase):
    def test_two_enumerations_keep_subtraction_orientation(self):
        path=(op('+',r(1),r(2)),op('*',r(0),r(3)),op('-',s(0),s(1)))
        direct,swapped=equivalent_paths(path)
        self.assertEqual(direct,path)
        self.assertEqual(swapped,(path[1],path[0],op('-',s(1),s(0))))

    def test_serial_orientation_not_commuted(self):
        path=(op('+',r(1),r(2)),op('*',r(0),s(0)))
        self.assertEqual(equivalent_paths(path),(path,))

    def test_disconnected_refused(self):
        path=(op('+',r(1),r(2)),op('*',r(0),r(3)))
        with self.assertRaises(ValueError): equivalent_paths(path)

    def test_four_step_extension_counts(self):
        path=(op('+',r(1),r(2)),op('*',r(0),r(3)),op('-',s(0),s(1)),op('+',s(2),r(4)))
        self.assertEqual(len(equivalent_paths(path)),2)
        path=(op('+',r(1),r(2)),op('*',r(0),r(3)),op('-',s(0),r(4)),op('+',s(2),s(1)))
        self.assertEqual(len(equivalent_paths(path)),3)
