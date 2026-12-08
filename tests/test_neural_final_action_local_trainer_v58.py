"""Focused trainer contracts, using synthetic examples only."""

import unittest

import numpy as np
import torch

from neural_final_action_local_v58 import LOCAL_RADIUS, Model, collate
from train_neural_final_action_local_v58 import BATCH, action_loss, draw_rows, window_receipt


def item(prompt,idx):
    return dict(prompt=prompt,prefix_value=25,final_number_index=idx,operation="sub",
                prefix_is_left=True,expected=17,depth=2)


class LocalTrainerTests(unittest.TestCase):
    def test_frozen_train_schedule_matches_v55(self):
        for seed in (37,83):
            for step in (1,57,650):
                old=np.random.default_rng(np.random.SeedSequence([552111,seed,step])).integers(0,429,BATCH)
                self.assertTrue(np.array_equal(draw_rows(seed,step,429),old))

    def test_empty_and_punctuation_only_windows_never_drop_rows(self):
        raw=[item("8",0),item("8. What remains?",0),
             item("8 stamps remain. There are 8 coins. What remains?",1)]
        x,y=collate(raw,arm="full",supervised=True)
        r=window_receipt(x,raw,y,radius=LOCAL_RADIUS)
        self.assertEqual(r["rows"],3)
        self.assertEqual(r["candidates"],4)
        self.assertEqual(r["target_empty_window"],1)
        self.assertEqual(r["target_no_letters"],2)
        self.assertEqual(y[:,0].tolist(),[0,0,1])
        for arm in ("local","global"):
            model=Model(arm)
            loss,stats=action_loss(model(**x),y,x["num_mask"])
            self.assertEqual(stats["rows"],3)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))


if __name__=="__main__":
    unittest.main()
