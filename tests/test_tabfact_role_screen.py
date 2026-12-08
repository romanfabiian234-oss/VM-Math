import unittest

from audit_tabfact_manual_roles import normalize
from audit_tabfact_official_pairs import canonical_url,classification


class TabfactRoleScreenTests(unittest.TestCase):
    def test_same_article_float_accept_only_known_path(self):
        p=canonical_url(["title","https://en.wikipedia.org/wiki/Sample_Table#Scores"])
        q=canonical_url(["other title","https://en.m.wikipedia.org/wiki/Sample%20Table"])
        self.assertEqual(p,q)
        self.assertIsNone(canonical_url(["name","https://example.com/wiki/Sample_Table"]))
        self.assertIsNone(canonical_url(None))

    def test_comparator_without_new_numeric_token(self):
        a=normalize("The given target was higher than the preceding score of 14.")
        b=normalize("The given target was lower than the preceding score of 14.")
        c=normalize("The given target was higher than the preceding score of 15.")
        self.assertEqual(classification(a,b)[0],"comparator")
        self.assertIsNone(classification(a,c))
