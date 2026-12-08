import unittest

import torch

from neural_alias_boundary_v109 import choose,evidence,validate


def item(id,group,answer):
    return dict(id=id,pair_id='twin',prompt='There were 6 red and 9 green. Question: What is the maximum?',
                values=[6,9],eligible=group,intent=1,answer_index=answer)


class BoundaryTest(unittest.TestCase):
    def test_cut_uses_original_physical_indices(self):
        feat,ix,allowed=evidence(torch.tensor([.2,5.,3.,-1.]))
        self.assertEqual(feat.shape,(3,10))
        self.assertEqual(choose(ix,allowed,2).tolist(),[False,True,True,False])

    def test_tie_rejects_only_the_ambiguous_cut(self):
        x,ix,allowed=evidence(torch.tensor([3.,1.,1.,0.]))
        self.assertEqual(allowed.tolist(),[True,False,True])
        self.assertFalse(choose(ix,allowed,2).any())
        self.assertEqual(choose(ix,allowed,3).tolist(),[True,True,True,False])

    def test_story_dependent_evidence_changes_between_score_gaps(self):
        a,*_=evidence(torch.tensor([3.,2.,1.]))
        b,*_=evidence(torch.tensor([3.,2.9,1.]))
        self.assertFalse(torch.equal(a[:,2:4],b[:,2:4]))

    def test_bad_scores_fail(self):
        for scores in ([1.],[0.,float('nan')]):
            with self.assertRaisesRegex(ValueError,'finite'):
                evidence(torch.tensor(scores))

    def test_gold_inventory_is_checked_not_trusted(self):
        rows=[dict(item(str(i),[bool(i%2),not bool(i%2)],1-i%2),pair_id=str(i//2))
              for i in range(24)]
        validate(rows)
        rows[0]['answer_index']=0
        with self.assertRaisesRegex(ValueError,'gold answer'):
            validate(rows)


if __name__=='__main__':
    unittest.main()
