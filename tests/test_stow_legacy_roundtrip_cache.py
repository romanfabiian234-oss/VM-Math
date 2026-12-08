from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

from stow_legacy_roundtrip_cache import NAME,audit


class LegacyRoundtripCacheTests(unittest.TestCase):
    def test_full_archive_roundtrip_and_pending_protection(self):
        with TemporaryDirectory() as td:
            root=Path(td);repo=root/'repo';repo.mkdir();state=root/'state'
            def git(*args):
                return subprocess.check_output(['git','-C',str(repo),*args],text=True).strip()
            git('init','-q')
            git('-c','user.name=Test','-c','user.email=test@example.invalid','commit','--allow-empty','-qm','test')
            lease=state/'paired-lease';lease.mkdir(parents=True);(lease/'owner.lock').touch()
            ledger=lease/'queue.json'
            parent=state/'complete-fit';parent.mkdir()
            portable=parent/NAME; raw=b'PK\x03\x04'+b'practice'*150000
            portable.write_bytes(raw);os.utime(portable,ns=(1_500_000_000_000_000_000,)*2)
            mtime=portable.stat().st_mtime_ns
            native=parent/'resume.pt';native.write_bytes(b'separate native')
            (parent/'result.json').write_text('{"config":{}}')
            manifest=state/'manifest.json'
            specs=[{'id':'complete-fit','args':[]},{'id':'dependent','args':['../state/complete-fit/portable-verified.pt']}]
            manifest.write_text(json.dumps(dict(jobs=specs)))
            states={k:{'status':s} for k,s in [('complete-fit','complete'),('dependent','pending')]}
            ledger.write_text(json.dumps(states))
            args=(repo,state,manifest,git('rev-parse','HEAD'),['complete-fit'],datetime.now(timezone.utc))
            with self.assertRaisesRegex(ValueError,'live/unverified'):
                audit(*args,apply=True)
            self.assertEqual(portable.read_bytes(),raw)
            states['dependent']['status']='complete';ledger.write_text(json.dumps(states))
            preview=audit(*args);receipt=audit(*args,apply=True)
            self.assertEqual(preview['files'],1)
            self.assertEqual(preview['fingerprints_sha256'],receipt['fingerprints_sha256'])
            self.assertFalse(portable.exists())
            self.assertEqual(native.read_bytes(),b'separate native')
            self.assertEqual(audit(*args,restore=True)['files'],1)
            self.assertEqual(portable.read_bytes(),raw)
            self.assertEqual(portable.stat().st_mtime_ns,mtime)
