import unittest

from clause_consensus import consensus
from clause_consensus_probe import enumerate_forward,panel


class ClauseConsensusTest(unittest.TestCase):
    def test_all_candidate_plans(self):
        for k in ('redundant','distractor_invalid','random','question'):
            for w,obs,allow in panel(670791,k,30):
                for truthful in (False,True):
                    a=consensus(w,obs,allow,truthful=truthful)
                    got=(a.target,a.value) if a.status=='proved' else None
                    self.assertEqual(got,enumerate_forward(w,obs,allow,truthful))

    def test_neither_confidence_nor_same_number_decides_question_identity(self):
        w=((1,2,2,2),(1,3,3,3))
        both={'ask','excluded'}
        a=consensus(w,(1,2,0,0),({'observed'},{'observed'},both,both))
        self.assertEqual(a.status,'unresolved')
