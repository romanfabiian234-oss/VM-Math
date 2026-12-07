import unittest
from fractions import Fraction as Q
from mass_questions import Measure, adaptive, histories, one_question, partition, stats


class MassQuestions(unittest.TestCase):
    def test_entropy_of_wrong_quantity_is_not_more_useful(self):
        options=(Measure(0),Measure(1))
        ys=((0,0,1),(0,1,2),(1,0,1),(1,1,2),(2,0,1),(2,1,2))
        self.assertEqual(stats(partition(ys,options[0]),2)[0],2)
        self.assertEqual(stats(partition(ys,options[1]),2)[0],1)
        self.assertEqual(one_question(ys,2,options,"entropy"),options[0])
        self.assertEqual(one_question(ys,2,options,"worst"),options[1])
        self.assertEqual(adaptive(ys,2,options,1)[:2],(1,Q(1)))

    def test_prior_paths_not_duplicated_by_zero_gaps(self):
        self.assertEqual(histories(2,[0,0,0]),((Q(2),)*4,))
        self.assertEqual(histories(2,[0,0,0],[(1,7)]),())
        self.assertIsNone(histories(100,[1,2,4,8,16],limit=8))

    def test_bounded_noise_buckets_overlap_and_keep_truth(self):
        from mass_questions import noise_partitions,noise_worst
        rows=((7,8),(8,9),(11,4))
        m=Measure(0,2)
        p=noise_partitions(rows,m,1)
        self.assertIn(rows[0],p[4])
        self.assertIn(rows[2],p[4])
        self.assertEqual(noise_worst(rows,m,1,1),3)

    def test_joint_histogram_agrees_with_explicit_paths(self):
        from collections import Counter
        from mass_questions import count_joint,joint_stats,observation
        g=(2,2,3,4,0,1)
        m=Measure(4,3)
        p=histories(6,g)
        counts,_=count_joint(6,g,(),1,m)
        self.assertEqual(counts,dict(Counter((z[1],observation(z,m)) for z in p)))
        self.assertEqual(joint_stats(counts),stats(partition(p,m),1))
