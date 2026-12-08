import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from zipfile import ZipFile, ZIP_STORED

from stow_completed_native_checkpoints import run


class NativeStow(unittest.TestCase):
    def test_completed_checkpoint_only_and_checksum_restore(self):
        with TemporaryDirectory() as d:
            root=Path(d);repo=root/'repo';repo.mkdir()
            state=root/'state';(state/'paired-lease').mkdir(parents=True)
            (state/'paired-lease'/'owner.lock').touch()
            work=state/'sample';work.mkdir()
            active=state/'protected';active.mkdir()
            for p in (work,active):
                with ZipFile(p/'resume.pt','w',compression=ZIP_STORED) as z:
                    z.writestr('state/data',b'weights!'*300_000)
            original=(work/'resume.pt').read_bytes()
            manifest=state/'queue-manifest.json'
            manifest.write_text(json.dumps(dict(jobs=[
                dict(id='sample',resume_path='../state/sample/resume.pt',needs=[],args=[]),
                dict(id='protected',resume_path='../state/protected/resume.pt',needs=[],args=[]),
                dict(id='later',needs=['protected'],args=[])
            ])))
            (state/'paired-lease'/'queue.json').write_text(json.dumps({
                'sample':dict(status='complete',finished_unix=70),
                'protected':dict(status='complete',finished_unix=75),
                'later':dict(status='pending')
            }))
            a=SimpleNamespace(repo=repo,state=state,manifest=manifest,finished_before='2000-01-01T00:00:00Z',
                              maximum=60,restore=None,apply=False)
            pre=run(a);self.assertEqual(pre['archived'],1)
            self.assertTrue((work/'resume.pt').is_file())
            a.apply=True;post=run(a)
            self.assertEqual(pre['identity_sha256'],post['identity_sha256'])
            self.assertFalse((work/'resume.pt').exists())
            self.assertTrue((active/'resume.pt').is_file())
            a.apply=False;a.restore='sample'
            run(a);self.assertEqual((work/'resume.pt').read_bytes(),original)
