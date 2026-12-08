from fractions import Fraction
import unittest
from unittest.mock import patch

import numpy as np
import torch

from train_constant_planner import CORE
from train_numeric_register_feedback import Feedback,encode,project


class NumericRegisterFeedbackTests(unittest.TestCase):
    def test_unknown_and_zero_and_constant_codes_are_distinct(self):
        a=encode(None)
        b=encode(Fraction(0))
        self.assertEqual(np.count_nonzero(a),0)
        self.assertEqual(np.count_nonzero(b[3:]),8)
        x,y=(encode(Fraction(i),control=True) for i in (333,902))
        self.assertTrue(np.array_equal(x,y))
        self.assertFalse(np.array_equal(encode(Fraction(333)),encode(Fraction(902))))

    def test_no_fallback_for_unsupported_and_zero_remains_reusable(self):
        fb=Feedback((None,None),project(4),"actual",[[Fraction(3),Fraction(7)]],[],{})
        def t(x):return torch.tensor([x])
        with patch("train_numeric_register_feedback.step_all",return_value=[Fraction(0)]) as mark:
            fb.observe(0,t(1),t(0),t(1))
            self.assertEqual(fb.slots[0][CORE],0)
            self.assertEqual(mark.call_count,1)
        k=torch.rand((1,CORE+1,4))
        self.assertTrue(torch.equal(k,fb.affect(k,1)))  # zero projector is a no-op
        with patch("train_numeric_register_feedback.step_all",return_value=[None]) as mark:
            fb.observe(1,t(3),t(0),t(CORE))
            self.assertFalse(fb.live[0])
            self.assertNotIn(CORE+1,fb.slots[0])
            fb.observe(2,t(0),t(0),t(1))
            self.assertEqual(mark.call_count,1)
        self.assertEqual(fb.history,[[Fraction(0)],[None],[None]])
