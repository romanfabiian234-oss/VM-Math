"""Regression: a malformed resource declaration must not poison the ready inbox."""
import json
import tempfile
import unittest
from pathlib import Path
from research_inbox import publish

class RecoveryIngressTest(unittest.TestCase):
    def test_invalid_budget_does_not_publish(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); source=p/'draft.json'; inbox=p/'ready'
            obj=dict(id='v233-budget-test',hypothesis='Admission validation',jobs=[
                dict(args=[],ram=60,max_threads=1,seconds=5,timeout=30)])
            source.write_text(json.dumps(obj))
            with self.assertRaisesRegex(ValueError,'ram'):
                publish(source,inbox)
            self.assertFalse(inbox.exists())
            obj['jobs'][0]['ram']=65
            source.write_text(json.dumps(obj))
            self.assertTrue(publish(source,inbox).is_file())

if __name__=='__main__':
    unittest.main()
