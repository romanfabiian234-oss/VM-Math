import unittest

from binding_panel import split_words
from learned_neural_ledger import batch, vocabulary
from ledger_paraphrase import direction_pairs, paraphrase_training
from neural_ledger_panel import ledger_pairs, quantities, seal


class NeuralLedgerParaphrases(unittest.TestCase):
    def test_semantic_supervision_does_not_change(self):
        base = ledger_pairs(345182,100,(3,4,5,6),diverse=True)
        a = paraphrase_training(base,"question")
        b = paraphrase_training(base,"both")
        self.assertNotEqual(seal(a),seal(b))
        voc = vocabulary(base,reserve_entities=True)
        for lhs,mid,rhs in zip(base,a,b,strict=True):
            for x,y,z in zip(lhs,mid,rhs,strict=True):
                self.assertEqual(y.ask,z.ask)
                self.assertEqual(x.body,y.body)
                self.assertEqual((x.signs,x.answer,x.roles,x.intent),(z.signs,z.answer,z.roles,z.intent))
                self.assertEqual(quantities(x),quantities(z))
        for p in a,b:
            self.assertFalse(batch([r for q in p for r in q],voc,canonical_names=True)[0].eq(1).any())

    def test_one_word_changes_intent_and_answer_not_story(self):
        for a,b in direction_pairs(77821,32,(3,4,5,6)):
            self.assertEqual(a.body,b.body)
            diff = [(x,y) for x,y in zip(split_words(a.ask),split_words(b.ask),strict=True) if x!=y]
            self.assertEqual(diff,[("to","from")])
            self.assertNotEqual(a.answer,b.answer)
            for row in (a,b):
                self.assertGreater(row.answer,0)
                self.assertEqual(row.answer,sum(x*y for x,y in zip(row.signs,quantities(row),strict=True)))
