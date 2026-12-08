"""Swap, OOV, and exact matched controls without corpus reads."""
import unittest

import torch

from neural_wordnet_indexed_v70 import Model,build_word_index,collate,collate_words
from neural_wordnet_relation_v68 import Model as V68,collate as collate_v68


class IndexedLexicalTest(unittest.TestCase):
    def test_exact_matched_init_symmetry_and_char_only_parity(self):
        rows=[("rough","coarse wool"),("Parallel","simultaneous movement")]
        known=build_word_index(["parallel","wool","rough","coarse movement"])
        torch.manual_seed(37);a=Model("indexed")
        torch.manual_seed(37);b=Model("hashed")
        torch.manual_seed(37);v=V68()
        self.assertTrue(all(torch.equal(y,b.state_dict()[k]) for k,y in a.state_dict().items()))
        self.assertEqual(tuple(a.word.weight.shape),(12000,4))
        self.assertLess(sum(p.numel() for p in a.parameters()),100000)
        for mode,m in (("indexed",a),("hashed",b)):
            z=m(**collate(rows,known,mode))
            self.assertTrue(torch.equal(z,m(**collate([(q,p) for p,q in rows],known,mode))))
            z.square().sum().backward()
            self.assertGreater(m.word_projection.weight.grad.abs().sum(),0)
            self.assertGreater(m.char.weight.grad.abs().sum(),0)
        out=[m(**collate(rows,{},mode)) for mode,m in (("indexed",a),("hashed",b))]
        self.assertTrue(torch.equal(out[0],out[1]))
        self.assertTrue(torch.equal(out[0],v(**collate_v68(rows,known_words=set()))))

    def test_known_unique_and_unknown_zero_both(self):
        x=build_word_index(["rough","coarse wool","parallel"])
        y=build_word_index(["parallel","wool coarse","rough"])
        self.assertEqual(x,y)
        self.assertEqual(list(x),["coarse","parallel","rough","wool"])
        for arm in ("indexed","hashed"):
            z=collate_words(["parallel","glorvy"],x,arm)
            self.assertGreater(z["word_ids"][0,0],0)
            self.assertEqual(z["word_ids"][1,0],0)
            self.assertTrue(z["char_ids"][1].any())
