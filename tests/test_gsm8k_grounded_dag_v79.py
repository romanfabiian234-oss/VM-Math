import unittest

from vm_gsm8k_grounded_dag_v79 import screen


def case(numbers, spans, answer):
    return screen(dict(question=numbers,answer=spans+'\n#### '+str(answer)),0)


class GroundedDagTest(unittest.TestCase):
    def test_branch(self):
        why,row=case('Counts: 2, 3, 7, 9.','<<2+3=5>> <<7+9=16>> <<5*16=80>>',80)
        self.assertIsNone(why)
        self.assertEqual(row['path'][-1],dict(op='*',left=('step',0),right=('step',1)))
        self.assertEqual(row['trace'],[5,16,80])

    def test_ambiguity_and_dead_steps(self):
        self.assertEqual(case('Counts: 2, 3, 5, 9.','<<2+3=5>> <<5*9=45>>',45)[0],
                         'ambiguous_numeric_provenance')
        self.assertEqual(case('Counts: 2, 3, 7, 9.','<<2+3=5>> <<7+9=16>>',16)[0],
                         'dead_or_disconnected_annotated_steps')
        self.assertEqual(case('Counts: 2, 3, 3, 9.','<<2+3=5>> <<5*9=45>>',45)[0],
                         'ambiguous_numeric_provenance')

    def test_safe_division(self):
        self.assertIsNone(case('Counts: 5, 7, 3.','<<5+7=12>> <<12/3=4>>',4)[0])
        self.assertEqual(case('Counts: 5, 8, 3.','<<5+8=13>> <<13/3=4>>',4)[0],
                         'inexact_division_or_arithmetic_mismatch')
