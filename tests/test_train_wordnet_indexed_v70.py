"""Focused V70 matched-ID/OOV contracts on synthetic lexical records only."""

from itertools import product
import string
import unittest

import torch

from neural_wordnet_indexed_v70 import Model,build_word_index,collate,collate_words,word_id
from train_wordnet_indexed_v70 import mapping_receipt


class IndexContractTests(unittest.TestCase):
    def words_that_collide(self):
        tokens=["token"+"".join(p) for p in product(string.ascii_lowercase,repeat=2)]
        provisional={w:1 for w in tokens}
        seen={}
        for w in tokens:
            h=word_id(w,provisional,"hashed")
            if h in seen:
                return seen[h],w
            seen[h]=w
        self.fail("synthetic tokens failed to exhibit a collision")

    def test_mapping_receipt_counts_assigned_and_oov(self):
        a,b=self.words_that_collide()
        index=build_word_index([b,a])
        self.assertEqual(index,build_word_index([a,b]))
        result=mapping_receipt(index,{"unlisted"})
        self.assertEqual(result["indexed"]["occupied_ids"],2)
        self.assertEqual(result["indexed"]["words_sharing_id"],0)
        self.assertEqual(result["hashed"]["occupied_ids"],1)
        self.assertEqual(result["hashed"]["words_sharing_id"],2)
        self.assertEqual(result["indexed"]["dev_nonzero_word_ids"],0)
        self.assertEqual(result["hashed"]["dev_nonzero_word_ids"],0)

    def test_states_shared_oov_character_only_exact_and_gradients_finite(self):
        a,b=self.words_that_collide();index=build_word_index([a,b,"orchard"])
        initial=[];oov=[]
        for arm in ("indexed","hashed"):
            torch.manual_seed(37);m=Model(arm)
            initial.append(tuple(v.detach().clone() for v in m.state_dict().values()))
            x=collate_words(["unlisted"],index,arm)
            self.assertTrue(torch.equal(x["word_ids"],torch.zeros_like(x["word_ids"])))
            oov.append(m.encode(**x))
            p=collate([(a,"orchard"),(b,"orchard")],index,arm)
            q=m(**p)
            loss=torch.nn.functional.binary_cross_entropy_with_logits(q,torch.tensor([1.,0.]))
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(all(v.grad is None or torch.isfinite(v.grad).all() for v in m.parameters()))
            self.assertTrue(m.word_projection.weight.grad.abs().sum()>0)
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(*initial,strict=True)))
        self.assertTrue(torch.equal(oov[0],oov[1]))


if __name__=="__main__":
    unittest.main()
