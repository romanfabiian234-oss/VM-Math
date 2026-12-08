import unittest

from validate_sibling_goal_reviews import approve


class PairedGoalReviewTest(unittest.TestCase):
    def test_requires_meaning_and_preserved_source_numbers(self):
        body="Mira has 8 red hoops and 4 blue hoops. Hilda has 6 boxes of 3 hoops each."
        source={"story":body+" How many in all?"}
        draft={"body":body,"queries":["How many hoops does Mira have?","How many hoops does Hilda have?"]}
        tree=("operator",0,("operator",0,("number",(0,)),("number",(1,))),
              ("operator",2,("number",(2,)),("number",(3,))))
        proof={"tree":tree,"answers":[12,18]}
        a=dict(ambiguity=False,formulas=["8+4","6*3"],units=["hoops","hoops"],referents=["Mira","Hilda"])
        b=dict(a,formulas=["4+8","3*6"])
        self.assertEqual(approve(source,proof,draft,[a,b]),"accepted_development_only")
        self.assertEqual(approve(source,proof,draft,[a,dict(b,formulas=["3*4","3*6"])]),
                         "reviewed_solution_differs_from_source")
        self.assertEqual(approve(source,proof,draft,[a,dict(b,ambiguity=True)]),"independent_scope_objection")
        with_change=dict(draft,body=body.replace("8 red","9 red"))
        self.assertEqual(approve(source,proof,with_change,[a,b]),"source_quantities_changed")
