import unittest

from neural_open_lexicon import encode,VOCAB_ADD,PREFIX,SUFFIX,UNKNOWN_CHAR


class OpenLexiconTests(unittest.TestCase):
    def test_controls_keep_operand_index_and_hide_only_spelling(self):
        d={"<unk>":1,"find":9,"1":10,"2":11}
        d.update({w:i for i,w in enumerate(VOCAB_ADD,100)})
        prompt="find three abc "
        a=encode(prompt+"12",d,"masked")
        b=encode(prompt+"12",d,"spelled")
        s=len(encode(prompt,d,"spelled"))
        self.assertEqual(a[s:],b[s:])
        self.assertEqual(a[s:],[10,11])
        self.assertEqual(a.count(d[UNKNOWN_CHAR]),8)
        self.assertEqual(b.count(d[UNKNOWN_CHAR]),0)
        self.assertEqual(a.count(d[PREFIX]),2)
        self.assertEqual(b.count(d[SUFFIX]),2)
        self.assertNotEqual(encode("abc",d,"spelled"),encode("xyz",d,"spelled"))
        self.assertEqual(encode("abc",d,"masked"),encode("xyz",d,"masked"))
        self.assertEqual(encode("find abc",d),[9,1])


if __name__=="__main__":
    unittest.main()
