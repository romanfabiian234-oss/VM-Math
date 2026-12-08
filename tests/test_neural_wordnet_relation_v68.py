"""Small synthetic lexical-pair tests; no corpus or cache use."""
import unittest

import torch

from neural_wordnet_relation_v68 import Model,collate,collate_words,known_token_set,EMBED_DIM


class RelationProbeTest(unittest.TestCase):
    def test_exact_pair_symmetry_and_both_branches_learn(self):
        rows=[("rough","coarse wool"),("cheery","merry"),("concurrent work","parallel")]
        torch.manual_seed(21);m=Model()
        normal=m(**collate(rows));rev=m(**collate([(b,a) for a,b in rows]))
        self.assertTrue(torch.equal(normal,rev))
        normal.square().sum().backward()
        for table in (m.word,m.char):
            self.assertGreater(table.weight.grad.abs().sum(),0)
        self.assertLess(sum(p.numel() for p in m.parameters()),100000)

    def test_unknown_word_mask_and_empty_input(self):
        known=known_token_set(["rough wool"])
        batch=collate_words(["rough","glorchy",""],known)
        self.assertGreater(batch["word_ids"][0,0],0)
        self.assertEqual(batch["word_ids"][1,0],0)
        self.assertTrue(batch["char_ids"][1].any())
        model=Model(True)
        words,mask=model.encode_with_mask(**batch)
        self.assertEqual(words.shape,(3,EMBED_DIM))
        self.assertEqual(mask.tolist(),[True,True,False])
        self.assertFalse(words[2].any())
        empty,mask=Model(False).encode_with_mask(**batch)
        self.assertEqual(mask.tolist(),[True,False,False])
        self.assertFalse(empty[1:].any())
        logits=model(**collate([("", "rough")],known))
        self.assertEqual(logits.item(),0.)
