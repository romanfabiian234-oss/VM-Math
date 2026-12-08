import unittest

from audit_stop_attribution import first_departure


class StopAttributionTest(unittest.TestCase):
    def test_reference_alignment_and_causal_order(self):
        good=[(0,(1,9),(2,)),(1,(7,),(8,))]
        a,b,stop=(0,2,9),(1,7,8),(4,0,0)
        self.assertEqual(first_departure([a,b,stop],good),(2,"exact_stop"))
        self.assertEqual(first_departure([a,stop,b],good),(1,"early_stop_after_prefix"))
        self.assertEqual(first_departure([stop,a,b],good),(0,"early_stop_at_start"))
        self.assertEqual(first_departure([a,b,b,stop],good),(2,"overrun_after_complete"))
        self.assertEqual(first_departure([a,(1,8,7),stop],good),(1,"wrong_operands"))
        self.assertEqual(first_departure([(2,2,9),stop,b],good),(0,"wrong_operator"))

    def test_needs_room_for_reference_stop(self):
        with self.assertRaises(ValueError):
            first_departure([(0,1,2)],[(0,(1,),(2,))])
