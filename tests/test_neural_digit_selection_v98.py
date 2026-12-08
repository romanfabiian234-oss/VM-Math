from unittest import TestCase
import torch
from neural_digit_selection_v98 import pick

class SelectionAdapter(TestCase):
    def test_uses_comparator_direction_and_preserves_earliest_tie(self):
        class Stub:
            calls=0
            def __call__(self,l,r,*,hard):
                assert hard
                self.calls+=1
                rel=(l[:,0]>r[:,0]).long()-(l[:,0]<r[:,0]).long()+1
                return {'terminal_logits':torch.nn.functional.one_hot(rel,3).float()}
        m=Stub()
        d=torch.tensor([[[2],[9],[9],[1]],[[6],[2],[2],[9]]])
        self.assertEqual(pick(m,d,'max').tolist(),[1,3])
        self.assertEqual(pick(m,d,'min').tolist(),[3,1])
        self.assertEqual(m.calls,6)
        with self.assertRaises(ValueError):pick(m,d,'nearest')
