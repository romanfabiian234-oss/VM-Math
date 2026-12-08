import unittest

from neural_trace_metrics import compare_shape


class TraceMetrics(unittest.TestCase):
    def test_shape_separates_order_and_early_stop(self):
        x=[(1,2,3),(0,1,2),(4,0,0),(0,0,0)]
        r=compare_shape(x,[0,1])
        self.assertEqual((r["has_stop"],r["equal_number_steps"],r["equal_operator_order"],
                          r["equal_operator_multiset"]),(1,1,0,1))
        self.assertEqual(compare_shape(x[:2],[1,0])["equal_operator_order"],0)
        self.assertEqual(compare_shape(x,None),{})
