"""Only original synthetic lexical and collation checks."""
import unittest
import zlib

import torch

from neural_grounded_dag_v79 import collate as legacy
from vm_dag_lexical_ids_v88 import build,collate,lexicon_sha256,token_id,validate_metadata


class LexicalIDsTest(unittest.TestCase):
    def test_frequency_lexical_ties_and_isolated_ids(self):
        a=build(["Rare rare apples. Miller sees 24.", "Miller and Ana own apples."])
        b=build(["Miller and Ana own apples.", "Rare rare apples. Miller sees 24."])
        self.assertEqual(a,b)
        self.assertEqual([a["apples"],a["miller"],a["rare"]],[1,2,3])
        self.assertNotIn("24",a);self.assertNotIn(".",a)
        self.assertTrue(all(1<=k<=1536 for k in a.values()))
        expected=1537+zlib.crc32(b"unseen")%511
        self.assertEqual(token_id("UNSEEN",a),expected)
        self.assertGreaterEqual(expected,1537)
        self.assertEqual(lexicon_sha256(a),lexicon_sha256(dict(reversed(list(a.items())))))
        validate_metadata(dict(lexicon=a,lexicon_sha256=lexicon_sha256(a)))
        with self.assertRaises(ValueError):validate_metadata(dict(lexicon=a,lexicon_sha256="0"*64))
        with self.assertRaises(ValueError):lexicon_sha256({"two":1,"word":1})

    def test_unchanged_numeric_and_character_layout(self):
        lines=["Ana had 8. Bo found 5. How many now?","Mo had 3, then lost 1. What remains?"]
        x=legacy(lines);same=collate(lines);y=collate(lines,build(lines))
        for k,v in x.items():
            self.assertTrue(torch.equal(v,same[k]))
            if k!="words":self.assertTrue(torch.equal(v,y[k]))
        self.assertFalse(torch.equal(x["words"],y["words"]))
        self.assertFalse(y["words"][~y["mask"]].any())
