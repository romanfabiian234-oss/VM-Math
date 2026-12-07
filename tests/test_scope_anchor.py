import unittest
from scope_anchor import make,feature


class ScopeAnchor(unittest.TestCase):
    def test_negation_outside_annotated_event_is_not_swallowed(self):
        row=make(11,("the receipt was not kept ; {e} did occur .",1))
        self.assertNotIn("l:not",feature(row,boundary=True))
        self.assertIn("w:not",feature(row))
        v=make(11,("the receipt was kept ; {e} did not occur .",0))
        self.assertIn("r:not",feature(v,boundary=True))
