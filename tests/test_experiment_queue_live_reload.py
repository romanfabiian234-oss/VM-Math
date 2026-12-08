"""A bad manifest generation must not abort jobs already admitted by the queue."""
import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from experiment_queue import atomic, read


class QueueLiveReload(unittest.TestCase):
    def test_invalid_append_during_live_job_then_valid_append(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            script=Path(__file__).resolve().parents[1]/"experiment_queue.py"
            (root/"worker.py").write_text(
                "import argparse,json,time\nfrom pathlib import Path\n"
                "p=argparse.ArgumentParser();p.add_argument('--out');p.add_argument('--threads');a=p.parse_args()\n"
                "if a.out=='first.json':\n"
                "  end=time.monotonic()+12\n"
                "  while not Path('release').exists() and time.monotonic()<end:time.sleep(.025)\n"
                "  assert Path('release').exists()\n"
                "Path(a.out).write_text(json.dumps({'ok':True}))\n"
            )
            def job(id):
                return dict(id=id,script="worker.py",args=["--out",id+".json"],
                            expected=id+".json",keys=["ok"],max_threads=1,priority=0,
                            ram=128,seconds=2,timeout=24)
            manifest, record=root/"manifest.json",root/"events"
            first, second=job("first"),job("second")
            atomic(manifest,{"jobs":[first]})
            def wait_event(evt):
                end=time.monotonic()+7
                while time.monotonic()<end:
                    if '"event": "'+evt+'"' in record.read_text():return
                    time.sleep(.025)
                self.fail(f"No {evt}: {record.read_text()}")
            with record.open("w") as log:
                p=subprocess.Popen([sys.executable,str(script),str(manifest),"--state","queue","--max-heavy","1"],
                                   cwd=root,stdout=log,stderr=subprocess.PIPE,text=True)
                try:
                    wait_event("start")
                    atomic(manifest,{"jobs":[first,{**second,"args":second["args"]+["--threads","2"]}]})
                    wait_event("queue_reload_rejected")
                    self.assertNotIn("second",read(root/"queue"/"queue.json"))
                    self.assertEqual(read(root/"queue"/"queue.json")["first"]["status"],"running")
                    atomic(manifest,{"jobs":[first,second]})
                    wait_event("queue_appended")
                    (root/"release").touch()
                    _,error=p.communicate(timeout=8)
                    self.assertEqual(p.returncode,0,error)
                finally:
                    (root/"release").touch()
                    if p.poll() is None:p.kill()
                    p.communicate()
            events=[json.loads(line) for line in record.read_text().splitlines()]
            self.assertEqual([i["job"] for i in events if i["event"]=="start"],["first","second"])
            self.assertEqual([i["job"] for i in events if i["event"]=="complete"],["first","second"])
            self.assertEqual(sum(i["event"]=="queue_reload_rejected" for i in events),1)
