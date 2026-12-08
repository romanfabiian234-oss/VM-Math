import unittest

import torch

from factored_neural_ledger import FactoredLedger
from learned_neural_ledger import batch, vocabulary
from neural_ledger_panel import ledger_pairs, seal


class FactoredNeuralLedger(unittest.TestCase):
    def test_fresh_recomposition_is_different_with_no_unknown_tokens(self):
        train = ledger_pairs(345182, 100, (3, 4, 5, 6), diverse=True)
        flags = dict(names=True, phrases=True, structural=True, matched_atoms=True)
        a = ledger_pairs(66213, 16, (3, 4, 5, 6), **flags)
        b = ledger_pairs(66213, 16, (3, 4, 5, 6), recomposed=True, **flags)
        self.assertNotEqual(seal(a), seal(b))
        vocab = vocabulary(train, reserve_entities=True)
        inputs = batch([r for pair in b for r in pair], vocab, canonical_names=True)
        self.assertFalse(inputs[0].eq(1).any())

    def test_main_gradient_reaches_role_and_intent_only_in_factor_route(self):
        train = ledger_pairs(14312, 8, (3, 4, 5, 6), diverse=True)
        vocab = vocabulary(train, reserve_entities=True)
        inputs = batch([r for p in train for r in p], vocab, canonical_names=True)
        reference = None
        for factor in (False, True):
            torch.manual_seed(37)
            net = FactoredLedger(vocab, factor)
            current = {k: v.detach().clone() for k,v in net.named_parameters()}
            if reference is None:
                reference = current
            else:
                self.assertEqual(current.keys(),reference.keys())
                self.assertTrue(all(torch.equal(current[k],reference[k]) for k in current))
            logits, _, _ = net(*inputs[:-1], return_roles=True)
            self.assertTrue(torch.equal(logits, net(*inputs[:-1])))
            self.assertTrue(torch.isfinite(logits).all())
            torch.nn.functional.cross_entropy(logits.flatten(0,1),inputs[-1].flatten()).backward()
            for parameter in (net.role_head.weight, net.intent_head.weight):
                if factor:
                    self.assertGreater(parameter.grad.abs().sum().item(), 0)
                else:
                    self.assertIsNone(parameter.grad)

    def test_reference_free_and_no_question_name_stays_finite(self):
        pairs = ledger_pairs(99, 2, (3,), diverse=True)
        vocab = vocabulary(pairs, reserve_entities=True)
        tok,ids,ask,pos,visible,_ = batch([x for p in pairs for x in p],vocab,canonical_names=True)
        tok[ask&(tok>=vocab.index("<entity0>"))]=1
        logits = FactoredLedger(vocab, True)(tok,ids,ask,pos,visible)
        self.assertEqual(logits.shape,(4,18,3))
        self.assertTrue(torch.isfinite(logits).all())
