import tempfile
import unittest
from pathlib import Path

from experiment_queue import atomic,deadline_policy,fits_deadline,lockfile,measured_cap,plan,read,valid
import os
import json
import subprocess
import sys
import time


class ResourceQueueTests(unittest.TestCase):
    def setUp(self):
        self.long=dict(id="l",priority=0,seconds=150,ram=750,max_threads=4)
        self.short=dict(id="s",priority=0,seconds=20,ram=200,max_threads=2)

    def test_longest_first_thread_share_and_hard_slot_limit(self):
        self.assertEqual(plan([self.short,self.long],[],7,5000,2,1500),(self.long,3))
        self.assertEqual(plan([self.short],[],1,5000,2,1500),(self.short,1))
        self.assertIsNone(plan([self.short],[dict(threads=1,ram=250),dict(threads=1,ram=250)],7,5000,2,1500))
        with self.assertRaises(ValueError):
            plan([self.short],[],7,5000,3,1500)

    def test_memory_admission_lets_small_job_run_safely(self):
        active=[dict(threads=2,ram=700,rss=350)]
        self.assertEqual(plan([self.long,self.short],active,7,2200,2,1500),(self.short,2))
        self.assertIsNone(plan([self.long,self.short],active,7,1800,2,1500))

    def test_atomic_json_and_single_owner_lock(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)
            lock=lockfile(p/"lease")
            try:
                self.assertIsNone(lockfile(p/"lease"))
                atomic(p/"state.json",{"history":[1,2],"steps":2})
                self.assertTrue(valid(p/"state.json",("history","steps")))
                self.assertFalse(valid(p/"state.json",("not-there",)))
                self.assertEqual(read(p/"state.json")["steps"],2)
            finally:
                os.close(lock)
            lock=lockfile(p/"lease")
            self.assertIsNotNone(lock)
            os.close(lock)


    def test_finish_by_keeps_job_timeout_and_reporting_reserve(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            self.assertIsNone(deadline_policy(p))
            self.assertTrue(fits_deadline({"timeout":440},None,1000))
            atomic(p/"deadline.json",{"finish_by":"2026-12-08T23:00:00+00:00","report_reserve_seconds":300})
            policy=deadline_policy(p)
            deadline=policy[0]
            self.assertTrue(fits_deadline({"timeout":440},policy,deadline-740))
            self.assertFalse(fits_deadline({"timeout":440},policy,deadline-739))
            self.assertFalse(fits_deadline({"timeout":20},policy,deadline))

    def test_deadline_rejects_ambiguous_naive_clock(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            atomic(p/"deadline.json",{"finish_by":"2026-12-08T15:00:00","report_reserve_seconds":300})
            with self.assertRaises(ValueError):
                deadline_policy(p)

    def test_measured_cap_uses_only_quality_matched_repetitions(self):
        def case(n,t,h="same"):
            return {"requested_jobs":n,"wall_s":t,"workloads":{"training":{"quality_sha256":h}}}
        evidence={"trials":[case(1,40),case(1,39),case(2,23),case(2,24)]}
        self.assertEqual(measured_cap(2,evidence),2)
        self.assertEqual(measured_cap(1,evidence),1)
        almost={"trials":[case(1,40),case(1,39),case(2,39),case(2,39)]}
        self.assertEqual(measured_cap(2,almost),1)
        changed={"trials":[case(1,40),case(1,39),case(2,50,"changed"),case(2,51)]}
        self.assertEqual(measured_cap(2,changed),2)


    def test_new_processes_lock_project_and_restart_without_duplicates(self):
        runner=Path(__file__).resolve().parents[1]/"experiment_queue.py"
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            (root/"work.py").write_text(
                "import argparse,json,time\np=argparse.ArgumentParser()\n"
                "p.add_argument('--threads');p.add_argument('--out');a=p.parse_args()\n"
                "time.sleep(.8)\nopen(a.out,'w').write(json.dumps({'ok':True}))\n")
            def job(k):
                return dict(id=k,script="work.py",args=["--out",k+".json"],ram=64,
                            seconds=1,max_threads=1,timeout=20,expected=k+".json",keys=["ok"])
            manifest=root/"manifest.json"
            atomic(manifest,{"jobs":[job("first"),job("second")]})
            cmd=[sys.executable,str(runner),str(manifest),"--state",str(root/"queue")]
            outer=subprocess.Popen(cmd,cwd=root,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
            try:
                until=time.monotonic()+6
                while not (root/"queue"/"first.1.stdout").exists() and time.monotonic()<until:
                    time.sleep(.02)
                other=subprocess.run(cmd[:-1]+[str(root/"other")],cwd=root,
                                     capture_output=True,text=True,check=True,timeout=4)
                self.assertIn("already_running",other.stdout)
                out,err=outer.communicate(timeout=10)
                self.assertEqual(outer.returncode,0,err)
                self.assertEqual(sum(json.loads(line).get("event")=="start" for line in out.splitlines()),2)
            finally:
                if outer.poll() is None:
                    outer.kill()
                    outer.communicate()
            atomic(manifest,{"jobs":[job("first"),job("second"),job("third")]})
            again=subprocess.run(cmd,cwd=root,capture_output=True,text=True,check=True,timeout=10)
            starts=[r["job"] for line in again.stdout.splitlines()
                    if (r:=json.loads(line)).get("event")=="start"]
            self.assertEqual(starts,["third"])
