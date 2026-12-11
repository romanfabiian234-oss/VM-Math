"""Integration test for the dispatcher, with ordinary subprocesses in an isolated fixture."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import experiment_queue as eq
from measure_vm_math_runtime import summarize

ENGINE=Path(eq.__file__).resolve()
WORKER="""import argparse, json
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--threads');p.add_argument('--resume',action='store_true')
p.add_argument('--out');p.add_argument('--checkpoint')
a=p.parse_args()
if a.checkpoint:
    assert a.resume and Path(a.checkpoint).read_text()=='complete checkpoint'
Path(a.out).write_text(json.dumps({'success':True,'resumed':a.resume}))
"""

class Recovery(unittest.TestCase):
    def run_fixture(self, mode):
        with tempfile.TemporaryDirectory(prefix='queue-reconciliation-') as temp:
            d=Path(temp); state=d/'ledger';state.mkdir()
            (d/'worker.py').write_text(WORKER)
            def job(key, needs=()):
                return dict(id=key,script='worker.py',args=['--out',str(d/(key+'.json'))],
                            expected=str(d/(key+'.json')),keys=['success'],needs=list(needs),
                            max_threads=1,ram=64,seconds=1,timeout=20,stdout_json=False)
            stale,next_job=job('stale'),job('next',('stale',))
            if mode in {'resume','empty','vanished'}:
                p=d/'checkpoint';stale['resume_path']=str(p)
                stale['args']+=['--checkpoint',str(p)]
                if mode in {'resume','empty'}:p.write_text('complete checkpoint' if mode=='resume' else '')
            if mode=='receipt':Path(stale['expected']).write_text('{"success":true}')
            m=d/'manifest.json'; m.write_text(json.dumps({'jobs':[stale,next_job]}))
            (state/'queue.json').write_text(json.dumps({'stale':dict(spec=eq.checksum(stale),
                 status='pending' if mode=='vanished' else 'running',attempts=1,pid=999999,threads=1,
                 **({'interrupted':True} if mode=='vanished' else {}))}))
            proc=subprocess.run([sys.executable,str(ENGINE),str(m),'--state',str(state),'--ordinary-group','--start-window-s','14'],
                     cwd=d,check=True,capture_output=True,text=True,timeout=20)
            events=[json.loads(l) for l in proc.stdout.splitlines()]
            json_data=json.loads((state/'queue.json').read_text())
            if mode=='resume':self.assertTrue(json.loads(Path(stale['expected']).read_text())['resumed'])
            return json_data,events

    def test_no_artifact_fails_and_skips_dependent(self):
        for mode in ('missing','empty','vanished'):
            with self.subTest(mode=mode):
                state,rows=self.run_fixture(mode)
                self.assertEqual(state['stale']['status'],'failed')
                self.assertEqual(state['stale']['attempts'],1)
                self.assertIsNone(state['stale']['exit'])
                self.assertNotIn('finished_unix',state['stale'])
                self.assertEqual(state['next']['skip_reason'],'upstream_failed')
                self.assertTrue(any(r['event']=='interruption_unrecoverable' for r in rows))
                self.assertFalse(any(r['event']=='start' for r in rows))

    def test_verified_receipt_is_recovered_without_invented_duration(self):
        state,rows=self.run_fixture('receipt')
        self.assertEqual(state['stale']['status'],'complete')
        self.assertEqual(state['stale']['attempts'],1)
        self.assertNotIn('finished_unix',state['stale'])
        self.assertEqual(state['next']['status'],'complete')
        self.assertEqual([r['job'] for r in rows if r['event']=='start'],['next'])

    def test_explicit_resume_artifact_allows_resume_not_fresh_start(self):
        state,rows=self.run_fixture('resume')
        self.assertEqual(state['stale']['attempts'],2)
        self.assertEqual(state['stale']['status'],'complete')
        self.assertEqual(state['next']['status'],'complete')
        self.assertEqual([r['job'] for r in rows if r['event']=='start'],['stale','next'])

    def test_unknown_end_is_not_counted_as_compute(self):
        r=summarize([dict(event='start',job='stale',time_unix=10),
                     dict(event='interruption_unrecoverable',job='stale',time_unix=90)],100)
        self.assertEqual(r['recorded_execution_union_s'],0)
        self.assertEqual(r['coverage_cautions']['observation_without_exact_end_not_credited'],1)

if __name__=='__main__':unittest.main()
