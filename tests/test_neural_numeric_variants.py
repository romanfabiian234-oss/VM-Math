import unittest

from neural_numeric_variants import eligible,evaluate,fingerprint,variant
from neural_trace_corpus import Unresolved,mentions


class NaturalNumbers(unittest.TestCase):
    def test_exact_dependency_and_only_one_matched_change(self):
        row=dict(question="A tree fills 20 baskets. A basket has 15 apples. How many apples from 10 trees?",
                 answer="<<20*15=300>> <<300*10=3000>> #### 3000")
        given,trace,values=eligible(row)
        new,answer=variant(row,given,trace,values,23)
        a=[v for _,v in given]
        b=[v for _,v in mentions(new)]
        self.assertEqual(fingerprint(row["question"]),fingerprint(new))
        self.assertEqual(sum(x!=y for x,y in zip(a,b,strict=True)),1)
        self.assertEqual(evaluate(b,trace)[-1],answer)
        self.assertEqual(len(row["question"]),len(new))

    def test_fixed_units_are_blocked(self):
        row=dict(question="He pays $27 and gets 2 $10 bills plus $3. What did he have?",
                 answer="<<2*10=20>> <<20+3=23>> <<27+23=50>> #### 50")
        given,trace,values=eligible(row)
        for k in range(40):
            text,_=variant(row,given,trace,values,k)
            self.assertIn("$10 bills",text)
        row["question"]="In February, "+row["question"]
        with self.assertRaises(Unresolved):
            eligible(row)


if __name__=="__main__":
    unittest.main()
