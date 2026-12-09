import unittest
import torch
from audit_hotpot_numeric_v113 import packet,scope
from train_hotpot_support_pair_v114 import features,pack

def row():
    return dict(id='one',question='Which gate leads to the observatory?',answer='17',type='bridge',
                supporting_facts={'title':['Bridge','Observatory'],'sent_id':[0,0]},
                context={'title':['Bridge','Observatory','Decoy'],'sentences':[
                    ['The Bridge leads to the observatory.'],
                    ['At the observatory, its gate number is 17.'],
                    ['The small gate is 23 or 28.']]})

class HotpotSourceTest(unittest.TestCase):
    def test_numeric_pointer_requires_unique_occurrence(self):
        r=row()
        self.assertEqual(scope(r,set())[0],'candidate')
        r['context']['sentences'][2][0]+=' Or 17.'
        self.assertEqual(scope(r,set())[0],'ambiguous_or_unsupported_answer_pointer')

    def test_blocked_document_and_bad_index_fail(self):
        r=row()
        self.assertEqual(scope(r,{'bridge'})[0],'cross_split_support_title')
        r['supporting_facts']['sent_id'][0]=99
        self.assertIsNone(packet(r))

    def test_ablation_preserves_candidate_and_label_identity(self):
        r=row();r['answer']='north gate'
        fs=features(r,set(),set())
        self.assertGreaterEqual(fs[1],0)
        x,m,y=pack([fs],'bridge')
        u,n,z=pack([fs],'no-bridge')
        self.assertTrue(torch.equal(m,n) and torch.equal(y,z))
        self.assertEqual(int(u[:,:,6:9].count_nonzero()),0)
        self.assertTrue(torch.equal(x[:,:,:6],u[:,:,:6]))
        self.assertIsNone(features(r,{'bridge'},set()))

if __name__=='__main__':
    unittest.main()
