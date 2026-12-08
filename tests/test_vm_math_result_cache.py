import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import time
from types import SimpleNamespace
import unittest

from audit_experiment_cpu import extract
from stow_verified_result_cache import run
from vm_math_result_cache import gzip_sibling, read_result_bytes, result_source


class ResultCacheTests(unittest.TestCase):
    def test_verified_archive_keeps_historical_attribution_and_restores(self):
        with TemporaryDirectory() as temp:
            root=Path(temp);repo=root/'repo';repo.mkdir()
            state=root/'state';(state/'paired-lease').mkdir(parents=True)
            (state/'paired-lease'/'owner.lock').touch()
            (repo/'reports').mkdir()
            def git(*args):
                return subprocess.check_output(['git','-C',str(repo),*args]).decode().strip()
            git('init','-q')
            now=time()-3600
            status=dict(status='complete',started_unix=now-1,finished_unix=now+2,threads=1)
            docs={name:(json.dumps(dict(cpu_seconds=.05,data='semantics '*8000,fixture=name))+'\n').encode()
                  for name in ('matched','mismatch','protected')}
            jobs=[]
            for name,raw in docs.items():
                parent=state/name;parent.mkdir()
                p=parent/'result.json';p.write_bytes(raw)
                os.utime(p,(now,now))
                (repo/'reports'/f'{name}.json.gz').write_bytes(gzip.compress(raw if name!='mismatch' else b'{}',mtime=0))
                jobs.append(dict(id=name,expected=f'../state/{name}/result.json',args=[]))
            jobs.append(dict(id='pending',expected='../state/pending/result.json',args=['../state/protected/result.json']))
            git('add','reports')
            git('-c','user.name=Test Agent','-c','user.email=test@example.invalid','commit','-qm','test snapshot')
            head=git('rev-parse','HEAD')
            ledger={name:status for name in docs};ledger['pending']=dict(status='pending')
            (state/'paired-lease'/'queue.json').write_text(json.dumps(ledger))
            manifest=state/'manifest.json';manifest.write_text(json.dumps(dict(jobs=jobs)))
            target=state/'matched'/'result.json'
            args=dict(repo=repo,state=state,head=head,manifest=manifest,restore=None,minimum=32768)
            sha=sha256(docs['matched']).hexdigest()
            expected=({'cpu_seconds':.05,'result_sha256':sha},None)
            self.assertEqual(extract(target,state,status),expected)
            preview=run(SimpleNamespace(**{**args,'apply':False}))
            self.assertEqual(preview['stowed'],1)
            self.assertTrue(target.is_file())
            receipt=run(SimpleNamespace(**{**args,'apply':True}))
            self.assertEqual(preview['identity_sha256'],receipt['identity_sha256'])
            self.assertFalse(target.exists())
            self.assertEqual(result_source(target),gzip_sibling(target))
            self.assertEqual(extract(target,state,status),expected)
            self.assertEqual(run(SimpleNamespace(**{**args,'apply':False,'restore':'matched'}))['sha256'],sha)
            self.assertEqual(target.read_bytes(),docs['matched'])
            self.assertEqual(extract(target,state,status),expected)
            self.assertTrue((state/'mismatch'/'result.json').is_file())
            self.assertTrue((state/'protected'/'result.json').is_file())

    def test_bounded_inflation_and_archive_symlink_policy(self):
        with TemporaryDirectory() as temp:
            p=Path(temp)/'result.json'
            q=gzip_sibling(p)
            q.write_bytes(gzip.compress(b'A'*50,mtime=0))
            with self.assertRaises(ValueError):
                read_result_bytes(q,limit=40)
            same=Path(temp)/'same.gz';q.rename(same);q.symlink_to(same)
            self.assertIsNone(result_source(p))
