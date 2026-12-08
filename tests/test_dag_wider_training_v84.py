from unittest import TestCase

from vm_dag_wider_training_v84 import MatchedSampler, matched_indices


def fake(i,depth,op,width):
    return dict(id=i,path=[dict(op=op)]*depth,numeric_char_spans=[(0,1)]*width)


class WiderSamplerTest(TestCase):
    def test_exact_and_fallback_are_aligned(self):
        control=[fake('a',2,'+',3),fake('b',3,'-',4),fake('c',4,'*',5)]
        wide=[control[0],fake('A',2,'+',3),control[1],fake('B',3,'-',5), control[2]]
        m=MatchedSampler(control,wide,37)
        ids, levels=m.draw([0,1,2],5,2)
        self.assertEqual(ids,(1,3,4))
        self.assertEqual(levels,('exact_width','depth_final_op','unchanged'))
        self.assertEqual(ids,matched_indices([0,1,2],control,wide,37,5,2))

    def test_default_budget_and_unchanged_identity(self):
        a=fake('a',2,'+',3)
        b=fake('B',2,'+',3)
        m=MatchedSampler([a],[a,b],37)
        ids,levels=m.draw([0]*24,0)
        self.assertEqual(ids.count(1),8)
        self.assertEqual(levels.count('unchanged'),16)
        self.assertEqual((ids,levels),m.draw([0]*24,0))
