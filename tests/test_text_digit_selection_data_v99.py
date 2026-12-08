from collections import Counter
import re
from unittest import TestCase
from vm_text_digit_selection_data_v99 import batch


class NumericSelectionTest(TestCase):
    def test_text_role_and_replay(self):
        for x in batch(37,0,192):
            clauses=x['prompt'].split('. ')
            self.assertIn('the '+x['group'],clauses[-1])
            digits=[(int(re.search(r'\d+',s)[0]),s.lower()) for s in clauses if re.search(r'\d+',s)]
            self.assertEqual([v for v,s in digits],x['values'])
            expected=[('the '+x['group']) in s for v,s in digits]
            self.assertEqual(expected,x['eligible'])
            chosen=min((i for i,ok in enumerate(expected) if ok),
                       key=lambda i:(x['values'][i]*(-1 if x['intent'] else 1),i))
            self.assertEqual(chosen,x['answer_index'])

    def test_diversity(self):
        a=batch(83,1,108)
        self.assertEqual(a,batch(83,1,108))
        self.assertEqual(Counter(r['intent'] for r in a),{0:54,1:54})
        self.assertEqual({sum(r['eligible']) for r in a},{2,3,4})
        self.assertEqual({len(r['values'])-sum(r['eligible']) for r in a},{1,2,3})
