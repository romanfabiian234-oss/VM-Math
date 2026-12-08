import unittest
import torch

from neural_ledger_panel import ledger_pairs,quantities
from learned_neural_ledger import SignLedger,batch,vocabulary,infer_amounts


class NeuralLedger(unittest.TestCase):
    def test_pair_has_valid_equal_inventory_and_distinct_derived_labels(self):
        for pair in ledger_pairs(412,80,(9,10,11,12),names=True,phrases=True):
            a,b=pair
            self.assertEqual(quantities(a),quantities(b))
            self.assertNotEqual(a.answer,b.answer)
            for row in pair:
                nums=quantities(row)
                self.assertEqual(len(nums),len(row.signs))
                self.assertGreaterEqual(len(nums),13)
                self.assertEqual(sum(x*y for x,y in zip(nums,row.signs,strict=True)),row.answer)
                self.assertTrue(set(row.signs)<={-1,0,1})

    def test_matched_arm_shapes_and_backward(self):
        pairs=ledger_pairs(1120,4,(3,4,5))
        rows=[r for p in pairs for r in p]
        voc=vocabulary(pairs)
        z=batch(rows,voc)
        for experimental in (False,True):
            model=SignLedger(len(voc),experimental)
            scores=model(*z[:-1])
            self.assertEqual(scores.shape,(8,18,3))
            loss=torch.nn.functional.cross_entropy(scores.flatten(0,1),z[-1].flatten())
            loss.backward()
            self.assertTrue(torch.isfinite(loss))

    def test_actual_neural_execution_agrees_given_gold_signs(self):
        from audit_neural_plan_execution import arithmetic
        from pathlib import Path
        pairs=ledger_pairs(377,8,(3,4,5))
        r=[z for pair in pairs for z in pair]
        model=arithmetic(Path("checkpoints/neural-digit37-pairs.npz"))
        self.assertEqual(infer_amounts(model,None,r,[p.signs for p in r]),[p.answer for p in r])

    def test_entity_placeholders_preserve_co_reference_after_renaming(self):
        a=ledger_pairs(755,5,(3,4,5))
        b=ledger_pairs(755,5,(3,4,5),names=True)
        aa=[r for p in a for r in p]; bb=[r for p in b for r in p]
        voc=vocabulary(a,reserve_entities=True)
        self.assertEqual([r.answer for r in aa],[r.answer for r in bb])
        self.assertFalse(torch.equal(batch(aa,voc)[0],batch(bb,voc)[0]))
        for original,renamed in zip(batch(aa,voc,canonical_names=True),batch(bb,voc,canonical_names=True),strict=True):
            self.assertTrue(torch.equal(original,renamed))
