from dataclasses import replace
import unittest

import torch
from torch.nn import functional as F

from audit_neural_ledger_roles import rerender
from learned_neural_ledger import SignLedger, batch, role_targets, vocabulary
from neural_ledger_panel import ledger_pairs, quantities, seal


class NeuralLedgerRoles(unittest.TestCase):
    def setUp(self):
        self.panel = ledger_pairs(77324, 4, (3, 4), names=True, phrases=True, structural=True)

    def test_rendering_preserves_fixture_and_does_not_echo_target_into_body(self):
        ordinary = rerender(self.panel, body=True, ask=True)
        self.assertNotEqual(seal(ordinary), seal(self.panel))
        for raw_pair, new_pair in zip(self.panel, ordinary, strict=True):
            self.assertEqual(new_pair[0].body, new_pair[1].body)
            for raw, new in zip(raw_pair, new_pair, strict=True):
                self.assertEqual(quantities(raw), quantities(new))
                self.assertEqual((raw.signs, raw.answer), (new.signs, new.answer))

    def test_training_labels_do_not_affect_inputs_or_panel_identity(self):
        rows = [r for p in self.panel for r in p]
        voc = vocabulary(self.panel, reserve_entities=True)
        z = batch(rows, voc, canonical_names=True)
        masks, intents = role_targets(rows, z[0].shape[1])
        self.assertEqual(int(masks.eq(0).sum()), sum(len(r.signs) for r in rows))
        self.assertEqual(int(masks.eq(1).sum()), sum(len(r.signs)-4 for r in rows))
        edited = [replace(r, roles=(), intent=-100) for r in rows]
        modified = [tuple(edited[i:i+2]) for i in range(0, len(edited), 2)]
        self.assertEqual(seal(self.panel), seal(modified))
        for before, after in zip(z, batch(edited, voc, canonical_names=True), strict=True):
            self.assertTrue(torch.equal(before, after))
        net = SignLedger(len(voc), True, role_heads=True)
        with_roles, token_roles, ask_mode = net(*z[:-1], return_roles=True)
        self.assertTrue(torch.equal(net(*z[:-1]), with_roles))
        aux = F.cross_entropy(token_roles.flatten(0,1), masks.flatten())+F.cross_entropy(ask_mode, intents)
        aux.backward()
        self.assertGreater(net.encoder.weight_ih_l0.grad.abs().sum().item(), 0)
