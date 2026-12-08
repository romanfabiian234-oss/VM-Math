"""V88 portable word-table attachment and CRC baseline invariants."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from neural_grounded_dag_v79 import Model,collate as original_collate
from train_neural_dag_lexicon_v88 import SCHEMA,load_model,score_row
from vm_dag_lexical_ids_v88 import build,collate,lexicon_sha256


TEXT="The original shop earns 8, and then spends 5 before saving 2. How many remain?"


class DagLexiconTrainerTests(unittest.TestCase):
    def test_portable_lexicon_attachment_and_public_only(self):
        lexicon=build([TEXT])
        old=original_collate([TEXT]); control=collate([TEXT])
        variant=collate([TEXT],lexicon=lexicon)
        self.assertTrue(all(torch.equal(v,control[k]) for k,v in old.items()))
        self.assertTrue(all(torch.equal(v,variant[k]) for k,v in old.items() if k!="words"))
        self.assertFalse(torch.equal(old["words"],variant["words"]))
        model=Model("neutral",allow_same_ref=True)
        weights={k:v.detach().numpy() for k,v in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as tmp:
            file=Path(tmp)/"test.npz"
            for arm in ("hash","exact"):
                meta=dict(schema=SCHEMA,arm=arm,allow_same_ref=True,lexicon=lexicon,lexicon_sha256=lexicon_sha256(lexicon))
                np.savez_compressed(file,metadata=np.asarray(json.dumps(meta)),**weights)
                m,c=load_model(file)
                self.assertEqual(m._v88_lexicon,lexicon if arm=="exact" else None)
                self.assertEqual(score_row(m,{"prompt":TEXT}),score_row(m,{"prompt":TEXT,"path":None}))
                self.assertEqual(c["lexicon_sha256"],lexicon_sha256(lexicon))
                meta["lexicon_sha256"]="0"*64
                np.savez_compressed(file,metadata=np.asarray(json.dumps(meta)),**weights)
                with self.assertRaises(ValueError):
                    load_model(file)


if __name__=="__main__":
    unittest.main()
