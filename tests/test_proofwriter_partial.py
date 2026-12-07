import unittest
from proofwriter_partial import read_partial,scope


class PartialOwaTest(unittest.TestCase):
    def test_unrecognized_context_is_not_complete(self):
        r=read_partial('Erin is cold. Erin seems acquainted with the visitors.')
        self.assertEqual(scope(r,'Erin is cold.'),'local-support')
        self.assertEqual(scope(r,'Erin is blue.'),'unread')

    def test_unambiguous_list_does_not_strip_attribution(self):
        r=read_partial('Erin is both red and blue. Rana is said to be green.',repair=True)
        self.assertEqual(scope(r,'Erin is blue.'),'local-support')
        self.assertEqual(scope(r,'Rana is green.'),'unread')
