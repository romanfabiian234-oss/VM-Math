from fractions import Fraction
import unittest

from word_bridge import LABELS,TPL,encode,execute,oracle,panel,parse


class WordBridge(unittest.TestCase):
    def test_hand_verified_exact_arithmetic(self):
        self.assertEqual(execute("discount",(Fraction(15), Fraction(80)),(True,False)),Fraction(68))
        self.assertEqual(execute("saving",(Fraction(80),Fraction(15)),(False,True)),Fraction(12))
        self.assertEqual(execute("tax",(Fraction(5),Fraction(15)),(False,True)),Fraction(23,4))
        self.assertEqual(execute("share",(Fraction(7),Fraction(3)),(False,False)),Fraction(7,3))
        self.assertIsNone(execute("share",(Fraction(7),Fraction(0)),(False,False)))
        self.assertIsNone(execute("add",(Fraction(7),Fraction(8)),(False,True)))

    def test_is_rejected_for_ambiguous_number_spans(self):
        for s in ("1,000 miles for 2 hours","1/4 pounds in 3 boxes","Solve 3x - 5 = 22",
                  "A 3 percent rise on 120 dollars", "Add 12 then 13 and 14"):
            self.assertFalse(parse(s)[1],s)

    def test_masks_numbers_and_preserves_operand_roles(self):
        a=encode("The coat costs 150 dollars with 12% off",True)
        b=encode("The coat costs 80 dollars with 60% off",True)
        c=encode("The coat costs 150% dollars with 12 off",True)
        self.assertTrue((a==b).all())
        self.assertFalse((a==c).all())

    def test_gold_recipe_all_known_templates(self):
        for split in (0,1,2):
            for e in panel(split,2):
                if e.label=="reject":continue
                _,n,p=parse(e.text)
                self.assertEqual(str(execute(e.label,n,p)),e.gold,e.text)

    def test_no_scaffold_crosses_the_split(self):
        sets=[{s for l in LABELS for s in TPL[l][i]} for i in range(3)]
        self.assertFalse(sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])


if __name__=="__main__":unittest.main()
