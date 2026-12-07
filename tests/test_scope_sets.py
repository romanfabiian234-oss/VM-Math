import unittest
from scope_sets import directions,threshold,prediction


class ScopeSets(unittest.TestCase):
    def test_finite_sample_quantile_is_conservative_at_small_count(self):
        self.assertEqual(threshold([.01,.2,.4],.1),1.)
        self.assertEqual(threshold([.01,.2,.4],.5),.2)
        self.assertEqual(prediction([.1,.1,.8],{"global":1}),("confirmed","denied","uncertain"))

    def test_uncertain_must_retain_both_event_choices(self):
        self.assertEqual(directions(("uncertain",)),{0,1})
        self.assertEqual(directions(("denied",)),{0})
        self.assertEqual(directions(()),set())
