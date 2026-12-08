import unittest

import torch

from learned_operation_triplets import OperationTriplets
from train_language_denoising import language_batch,masked_logits,question


class LanguageWarmupTest(unittest.TestCase):
    def test_keeps_protected_quantity_slots_and_same_sparse_targets(self):
        w,p=question("Three green boxes hold 12 buttons and four blue boxes hold 21 buttons. Which box has more buttons?")
        dic={n:i for i,n in enumerate(("<pad>","<unk>","<question>","<masked>",*sorted(set(w)-{"<question>"})))}
        data=[[(12,w,p)],[(31,w,p)]]
        a=language_batch(data,dic,37,108,"ordered")
        b=language_batch(data,dic,37,108,"scrambled")
        self.assertTrue(all(torch.equal(x,y) for x,y in zip(a[1:],b[1:],strict=True)))
        for i in range(len(a[0])):
            self.assertEqual(a[0][i].sort().values.tolist(),b[0][i].sort().values.tolist())
            self.assertTrue(torch.equal(a[0][i,a[1][i][a[2][i]]],b[0][i,b[1][i][b[2][i]]]))
        self.assertFalse(torch.equal(a[0],b[0]))
        model=OperationTriplets(len(dic),True,True)
        z=masked_logits(model,*a[:-1])
        self.assertEqual(tuple(z.shape),(len(a[-1]),len(dic)))
        torch.nn.functional.cross_entropy(z,a[-1]).backward()
        self.assertIsNotNone(model.enc.weight_hh_l0.grad)
        self.assertIsNone(model.reconcile.grad)

    def test_trainer_validation_refuses_source_labels_via_hash(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from train_language_denoising import corpus
        with TemporaryDirectory() as d:
            f=Path(d)/"bad.json"
            f.write_text('{"rationale":"label"}')
            with self.assertRaisesRegex(ValueError,"question-only manifest mismatch"):
                corpus(f)
