import unittest

from audit_experiment_ledger import coverage,summary


class ExperimentLedgerTests(unittest.TestCase):
    def test_avoid_double_counting_and_false_gap(self):
        self.assertEqual(coverage([(10.,20.),(16.,23.),(23.,25.),(26.,30.),(30.,30.)]),(19.,2))

    def test_only_observed_completed_intervals_within_window(self):
        data={"a":{"status":"complete","started_unix":10,"finished_unix":13,"wall_s":2.9,"peak_rss_mib":400,"attempts":1},
              "b":{"status":"failed","started_unix":12,"finished_unix":17,"peak_rss_mib":200,"attempts":2},
              "c":{"status":"running","started_unix":11},
              "d":{"status":"complete","started_unix":2,"finished_unix":9}}
        r=summary(data,10,20)
        self.assertEqual(r["job_counts"],{"complete":1,"failed":1})
        self.assertEqual(r["known_interval_sum_seconds"],8.0)
        self.assertEqual(r["known_interval_union_seconds"],7.0)
        self.assertEqual(r["sum_child_wall_when_available"],2.9)
        self.assertEqual(r["peak_concurrent_observed"],2)
