import unittest
from fractions import Fraction as Q
from mass_gap import possible


class Gap(unittest.TestCase):
    def test_nonnegative_constraints_resolve_direction(self):
        self.assertEqual(possible(1,[Q(3,2)]).values,(Q(5,2),))
        self.assertEqual(possible(3,[Q(3,2)]).values,(Q(3,2),Q(9,2)))

    def test_late_constraint_propagates_to_prior_question(self):
        self.assertEqual(possible(10,[3,5],[(2,12)],position=1).values,(7,))
        self.assertEqual(possible(10,[3,5],[(2,12),(2,13)]).status,"inconsistent")

    def test_bound_is_not_misreported_as_ambiguity(self):
        self.assertEqual(possible(100,[1,2,4,8,16],max_states=3).status,"resource_bound")
        self.assertEqual(possible(10,[0]*60).values,(10,))

    def test_two_anchors_avoid_state_explosion(self):
        from mass_gap import intersect_anchored
        gaps=tuple(2**i for i in range(18))
        start=2**19
        end=start+sum(gaps)
        self.assertEqual(possible(start,gaps,[(18,end)],position=9,max_states=1024).status,
                         "resource_bound")
        self.assertEqual(intersect_anchored(start,end,gaps,at=9,max_states=1024).values,
                         (start+sum(gaps[:9]),))
