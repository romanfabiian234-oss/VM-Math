import unittest

from screen_drop_same_passage_extrema_v110 import direction,mine


def qa(question,number,id):
    return dict(question=question,query_id=id,answer=dict(number=str(number),date={},spans=[]))


class DropContrastTest(unittest.TestCase):
    def test_direction_rejects_mixed_comparatives(self):
        self.assertEqual(direction('What was the highest?'),1)
        self.assertEqual(direction('What was the shortest?'),0)
        self.assertIsNone(direction('Largest minus the smallest?'))

    def test_selection_requires_same_direction_distinct_targets(self):
        article='https://en.wikipedia.org/wiki/Unit_test'
        train={'a':dict(wiki_url=article,passage='Entries are 13, 25, and 41.',
                        qa_pairs=[qa('What was the greatest in spring?',25,'a'),
                                  qa('What was the greatest in autumn?',13,'b'),
                                  qa('What was the shortest?',13,'c')])}
        out=mine(train,{})
        self.assertEqual(out['counts']['same_direction_distinct_target_pairs'],1)
        self.assertEqual(out['counts']['both_nonglobal'],1)
        self.assertEqual(mine(train,train)['articles'],0)

    def test_repeated_answer_numeral_is_not_a_unique_pointer(self):
        train={'a':dict(wiki_url='https://en.wikipedia.org/wiki/Unit_test',passage='Entries were 13, 13, and 41.',
                        qa_pairs=[qa('What was the greatest in autumn?',13,'b')])}
        self.assertEqual(mine(train,{})['counts']['questions'],0)


if __name__=='__main__':
    unittest.main()
