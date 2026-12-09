"""Actual local subprocess and lease tests for outcome-driven dispatch."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

from experiment_queue import atomic, inspect, read

RUNNER=Path(__file__).resolve().parents[1]/"experiment_queue.py"


def job(k, extra=(), needs=(), when=None):
    value=dict(id=k,script="worker.py",args=["--out",k+".json",*extra],expected=k+".json",
               needs=list(needs),keys=["decision"],max_threads=1,ram=128,seconds=1,timeout=30)
    if when is not None:
        value["when"]=dict(job="probe",field="decision",equals=when)
    return value


class OutcomeQueue(unittest.TestCase):
    def invoke(self, root):
        return [sys.executable,str(RUNNER),str(root/"manifest.json"),"--state",str(root/"queue")]

    def test_outcome_dispatches_only_selected_branch_and_propagates_skip(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/"worker.py").write_text(
                "import argparse,json,pathlib\n"
                "p=argparse.ArgumentParser();p.add_argument('--out');p.add_argument('--threads');"
                "p.add_argument('--unknown',action='store_true');a=p.parse_args()\n"
                "pathlib.Path(a.out).write_text(json.dumps({'decision':None if a.unknown else 'review'}))\n")
            rows=[job("probe"),job("review",needs=["probe"],when="review"),
                  job("reject",needs=["probe"],when="reject"),job("descendant",needs=["reject"])]
            atomic(root/"manifest.json",{"jobs":rows})
            result=subprocess.run(self.invoke(root),cwd=root,text=True,capture_output=True,check=True,timeout=10)
            events=[json.loads(l) for l in result.stdout.splitlines()]
            starts=[e["job"] for e in events if e["event"]=="start"]
            self.assertEqual(starts,["probe","review"])
            self.assertEqual({e["job"] for e in events if e["event"]=="skipped"},{"reject","descendant"})
            self.assertEqual(inspect(root/"queue")["live_jobs"],[])
            self.assertEqual(inspect(root/"queue")["counts"]["complete"],2)
            rows[0]["args"].append("--unknown")
            atomic(root/"manifest.json",{"jobs":rows})
            result=subprocess.run(self.invoke(root)[:-1]+[str(root/"unknown")],cwd=root,
                                  text=True,capture_output=True,check=True,timeout=10)
            self.assertIn("unverified_outcome_receipt",result.stdout)
            self.assertEqual(inspect(root/"unknown")["counts"]["skipped"],0)
            self.assertFalse((root/"descendant.json").exists())

    def test_killed_child_resumes_once_and_live_state_has_lease(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/"worker.py").write_text(
                "import argparse,json,pathlib,time\n"
                "p=argparse.ArgumentParser();p.add_argument('--out');p.add_argument('--threads');"
                "p.add_argument('--resume',action='store_true');a=p.parse_args()\n"
                "ck=pathlib.Path('checkpoint');out=pathlib.Path(a.out)\n"
                "if a.resume:\n"
                " assert ck.read_text()=='step 3';out.write_text(json.dumps({'decision':'resumed-3'}))\n"
                "else:\n"
                " ck.write_text('step 3');time.sleep(24)\n")
            atomic(root/"manifest.json",{"jobs":[{**job("restart"),"resume_path":"checkpoint"}]})
            command=self.invoke(root)
            p=subprocess.Popen(command,cwd=root,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
            pid=None
            try:
                until=time.monotonic()+5
                while time.monotonic()<until:
                    info=inspect(root/"queue")
                    if info["live_jobs"] and (root/"checkpoint").exists():
                        pid=info["live_jobs"][0]["pid"]
                        break
                    time.sleep(.03)
                self.assertIsNotNone(pid)
                self.assertTrue(info["coordinator_lease"])
                p.kill();p.communicate(timeout=5)
                self.assertFalse(inspect(root/"queue")["coordinator_lease"])
                self.assertEqual(len(inspect(root/"queue")["live_jobs"]),1)
                import os,signal
                os.kill(pid,signal.SIGKILL)
                until=time.monotonic()+3
                while inspect(root/"queue")["live_jobs"] and time.monotonic()<until:
                    time.sleep(.03)
                self.assertEqual(len(inspect(root/"queue")["recorded_running_without_lease"]),1)
                result=subprocess.run(command,cwd=root,text=True,capture_output=True,check=True,timeout=10)
                self.assertIn("available_after_interruption",result.stdout)
                self.assertEqual(read(root/"restart.json")["decision"],"resumed-3")
                self.assertEqual(read(root/"queue"/"queue.json")["restart"]["attempts"],2)
                pid=None
            finally:
                if p.poll() is None:
                    p.kill()
                p.communicate()
                if pid is not None:
                    import os,signal
                    try:os.kill(pid,signal.SIGKILL)
                    except ProcessLookupError:pass


if __name__=="__main__":
    unittest.main()
