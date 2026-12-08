from pathlib import Path
import unittest

from audit_adaptive_rational_input import actual,load_stack
from cached_rational_width import solve_cached

STACK = Path(__file__).resolve().parents[1]/"checkpoints"


class CachedRationalWidthTest(unittest.TestCase):
    def test_locally_reuses_only_completed_side_certificates(self):
        st=load_stack(STACK,37)
        a=solve_cached("x / 3 / 2 = 32768 / 32767",*st)
        b=solve_cached("x / 3 / 2 = 32768 / 32767",*st,reuse=False)
        self.assertEqual(actual(a),actual(b))
        self.assertEqual(a["work"],dict(tree_calls=2,terminal_calls=2,tree_cache_hits=2))
        self.assertEqual(b["work"],dict(tree_calls=4,terminal_calls=2,tree_cache_hits=0))
        c=solve_cached("x = 2 - (x*x)",*st)
        self.assertEqual((c["status"],c["work"]["tree_cache_hits"]),("nonlinear_product",0))
