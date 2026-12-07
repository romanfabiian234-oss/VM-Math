import unittest
from clock_math import solve,minutes,Unsupported

class ClockTest(unittest.TestCase):
    def test_noon_midnight_and_offsets(self):
        self.assertEqual(minutes("12:00 AM"),0)
        self.assertEqual(minutes("12:00 PM"),720)
        self.assertEqual(solve("What is 5 minutes after 11:57 PM?","strict"),"12:02 AM")
        self.assertEqual(solve("What is 5 minutes before 12:02 AM?","strict"),"11:57 PM")

    def test_chronology_is_explicit(self):
        prefix="How many minutes are there between 11:57 PM and 12:02 AM"
        with self.assertRaisesRegex(Unsupported,"ambiguous_day_order"):solve(prefix+"?","strict")
        self.assertEqual(solve(prefix+" on the same day?","strict"),1435)
        self.assertEqual(solve(prefix+", taking the second time as the next occurrence?","strict"),5)
        with self.assertRaises(Unsupported):minutes("13:00 PM")
