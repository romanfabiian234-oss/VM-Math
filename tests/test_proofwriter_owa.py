import unittest
from proofwriter_owa import Unsupported,closure,decide,parse_query,parse_theory


class OwaTest(unittest.TestCase):
    def test_negative_fact_propagates_without_contraposition(self):
        fs,rs=parse_theory('If someone is cold then they are furry. Erin is not furry.')
        derived=closure(fs,rs)
        self.assertEqual(decide(derived,parse_query('Erin is cold.')),'unknown')
        self.assertEqual(decide(derived,parse_query('Erin is furry.')),'refuted')

    def test_explicit_variables_proxy_distinct_named_subjects(self):
        fs,rs=parse_theory('If someone needs the bear then they chase the bear. The bald eagle needs the bear.',wide=True)
        got=closure(fs,rs)
        self.assertEqual(decide(got,parse_query('The bald eagle chases the bear.',wide=True)),'proved')
        self.assertEqual(decide(got,parse_query('The bear chases the bald eagle.',wide=True)),'unknown')

    def test_unparsed_sentences_are_not_removed(self):
        with self.assertRaises(Unsupported):
            parse_theory('Erin is either red or green. Erin is furry.')
        with self.assertRaises(Unsupported):
            parse_theory('Erin is small. If Erin is small then someone is blue.')
