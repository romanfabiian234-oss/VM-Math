from collections import Counter
from unittest import TestCase

from vm_digit_relation_data_v97 import batch


class DigitRelationDataTest(TestCase):
    def test_independent_prefix_reference_and_balance(self):
        for w in (1,2,3):
            left,right,labels=batch(37,0,w,90)
            counts=Counter()
            for a,b,y in zip(left,right,labels,strict=True):
                def value(arr):
                    return int(''.join(map(str,arr)))
                gold=[0 if value(a[:i])<value(b[:i]) else 2 if value(a[:i])>value(b[:i]) else 1
                      for i in range(1,w+1)]
                self.assertEqual(y,gold)
                first=next((k for k in range(w) if a[k]!=b[k]),None)
                counts[y[-1],first]+=1
            self.assertEqual(counts[1,None],30)
            for rel in (0,2):
                self.assertEqual([counts[rel,k] for k in range(w)],[30//w]*w)

    def test_short_batches_cover_strata_across_steps(self):
        final=[]
        for step in range(9):
            _,_,labels=batch(83,step,3,1)
            final+=labels
        self.assertEqual(Counter(x[-1] for x in final),{0:3,1:3,2:3})
        self.assertEqual(len(set(map(tuple,final))),7)
        self.assertEqual(batch(83,1,3,7),batch(83,1,3,7))
