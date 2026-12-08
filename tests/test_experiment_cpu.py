import json
import os
from pathlib import Path
import tempfile
import unittest

from audit_experiment_cpu import audit,extract


class AuditCPUTest(unittest.TestCase):
    def test_time_and_scope_reject_stale_results(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            f=root/"result.json"
            f.write_text('{"cpu_seconds":7.25}')
            s={"started_unix":100,"finished_unix":110,"threads":2}
            os.utime(f,(108,108))
            row,err=extract(f,root,s)
            self.assertIsNone(err);self.assertEqual(row["cpu_seconds"],7.25)
            self.assertEqual(extract(f,root/"other",s)[1],"out_of_result_scope")
            os.utime(f,(91,91))
            self.assertEqual(extract(f,root,s)[1],"result_time_mismatch")

    def test_counts_only_completed_files_with_explicit_cpu(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for name,v in (("a",{"cpu_seconds":7.25}),("b",{"wall_seconds":7})):
                f=root/f"{name}.json"
                f.write_text(json.dumps(v));os.utime(f,(108,108))
            s=dict(started_unix=100,finished_unix=110,threads=2,status="complete",wall_s=10)
            queue=dict(a=s,b=s,c=s|{"status":"failed"})
            m={"jobs":[{"id":k,"expected":f"{k}.json"} for k in queue]}
            answer=audit(queue,m,root,root,90,120)
            self.assertEqual(answer["attributed_complete"],1)
            self.assertEqual(answer["counted_cpu_seconds"],7.25)
            self.assertEqual(answer["omitted"],{"no_explicit_cpu_seconds":1,"failed_jobs_not_attributed":1})
