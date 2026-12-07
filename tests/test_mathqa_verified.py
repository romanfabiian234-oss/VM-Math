from fractions import Fraction as Q
import unittest

from mathqa_verified import Approved, Rejected, compile_program, family, structural_groups, verify


class MathQAVerificationTests(unittest.TestCase):
    def test_replays_exact_numbers_and_checks_unique_option(self):
        e={"Problem":"A stockpile has 12 items and 3 are removed.",
           "linear_formula":"subtract(n0,n1)|","options":"a ) 15 , b ) 9 , c ) 0 , d ) 4 , e ) 1/2", "correct":"b"}
        self.assertEqual(verify(e).gold,9)
        with self.assertRaisesRegex(Rejected,"does_not_match_option"):
            verify(dict(e,correct="a"))
        with self.assertRaisesRegex(Rejected,"ambiguous_options"):
            verify(dict(e,options=e["options"].replace("d ) 4","d ) 9")))

    def test_disallows_dead_steps_and_future_registers(self):
        for f in ("add(n0,n1)|subtract(n0,n1)","divide(#0,n1)","add(n0,unknown)"):
            with self.subTest(f=f),self.assertRaises(Rejected):
                compile_program(f,[Q(7),Q(3)])

    def test_structural_groups_never_train_with_official_test(self):
        _,x=compile_program("add(n0,n1)|divide(#0,n0)",[Q(2),Q(5)])
        _,y=compile_program("add(n1,n0)|divide(#0,n1)",[Q(2),Q(5)])
        self.assertEqual(family(x),family(y))
        a=Approved("first",family(x),"same","",Q(1))
        b=Approved("second","another","same","",Q(1))
        c=Approved("third","test-only","novel","",Q(1))
        rows,count=structural_groups([("train.json",a),("train.json",b),("test.json",c)])
        self.assertEqual(count,1)
        self.assertEqual(rows["official_test_unseen_family"],[("test.json",c)])
        self.assertEqual(sum(len(rows[k]) for k in ("train","dev","structural_test")),0)
