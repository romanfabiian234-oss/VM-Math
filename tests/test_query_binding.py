import unittest
import torch

from binding_panel import panel,split_words
from learned_query_binding import BindingNet, ContextualBinding, rows_batch


class QueryBinding(unittest.TestCase):
    def test_pairs_same_story_different_targets_and_valid_programs(self):
        for flags in ({},{"fresh_names":True,"fresh_phrases":True},{"diverse":True}):
            for l,r in panel(83643,100,**flags):
                self.assertEqual(l.story,r.story)
                self.assertNotEqual(l.ask,r.ask)
                self.assertNotEqual(l.answer,r.answer)
                self.assertEqual(l.family,r.family)
                bank=[int(x) for x in split_words(l.story) if x.isdigit()]
                for row in (l,r):
                    x,y=bank[row.left],bank[row.right]
                    self.assertEqual(row.answer,(x+y,x-y,x*y)[row.op])
                if l.family=="transfer":
                    self.assertEqual({l.op,r.op},{0,1})
                    self.assertEqual(l.right,r.right)

    def test_initial_forward_equal_identity_signal_learns(self):
        a,b=BindingNet(False),BindingNet(True)
        b.load_state_dict(a.state_dict())
        x=rows_batch([r for p in panel(666,3) for r in p])
        x0,x1=a(*x[:-1]),b(*x[:-1])
        for u,v in zip(x0,x1,strict=True):
            self.assertTrue(torch.equal(u,v))
        x1[1].sum().backward()
        self.assertTrue(torch.isfinite(b.echo.grad).all())
        self.assertGreater(float(b.echo.grad.abs()),0)

    def test_operation_residual_is_zero_initially_but_learns(self):
        a,b=ContextualBinding(False),ContextualBinding(True)
        b.load_state_dict(a.state_dict())
        x=rows_batch([r for p in panel(778,4,diverse=True) for r in p])
        y,z=a(*x[:-1]),b(*x[:-1])
        for u,v in zip(y,z,strict=True):
            self.assertTrue(torch.equal(u,v))
        torch.nn.functional.cross_entropy(z[0],x[-1][:,0]).backward()
        self.assertGreater(float(b.local_operator[-1].weight.grad.abs().sum()),0)
