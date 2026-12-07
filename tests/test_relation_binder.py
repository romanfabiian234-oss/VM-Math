import unittest
from relation_binder import TRAIN,HELD,contact,example,grammar,induct


class RelationBinder(unittest.TestCase):
    def test_mass_relations_both_query_directions(self):
        for f in (*TRAIN,*HELD):
            for i in range(8):
                e=example(633+i,f,i)
                self.assertEqual(contact(e,grammar(e.sentence)),e.expected)

    def test_wrong_formalization_can_give_exact_but_wrong_value(self):
        e=example(23,"passive_from",3)
        self.assertIsNotNone(contact(e,1))
        self.assertNotEqual(contact(e,1),e.expected)

    def test_induction_is_repeatable(self):
        xs=[example(i,TRAIN[i%3],i) for i in range(12)]
        self.assertEqual(induct(xs,11),induct(xs,11))

    def test_composed_reversal_and_explicit_negation(self):
        from relation_binder import composed,generated_composed
        for f in ("tail","prefix","reference","unconfirmed","not"):
            for word in ("more","less","heavier","lighter"):
                e=generated_composed(19441,f,word,"kg")
                self.assertEqual(contact(e,composed(e.sentence)),e.expected)

    def test_anchor_quantity_query_and_incompatible_entity(self):
        from relation_binder import answer_composed
        a="compared with item_2 , item_1 weighs lighter by 400 g ."
        self.assertEqual(answer_composed(a,"item_2 weighs 3 kg .","weight of item_1 in g ?"),2600)
        self.assertIsNone(answer_composed(a,"item_3 weighs 3 kg .","weight of item_1 in g ?"))
        self.assertIsNone(answer_composed(a,"item_2 weighs 3 g .","weight of item_1 in g ?"))
