from pathlib import Path
import subprocess
import tempfile
from unittest import TestCase

from verify_vm_math_immutable_suite_v91 import snapshot

class ImmutableSuite(TestCase):
    def test_reads_committed_bytes_and_fails_closed_on_links(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            def git(*args):
                return subprocess.check_output(('git','-c','user.name=Example','-c','user.email=example@example.invalid',*args),cwd=root,stderr=subprocess.PIPE).decode().strip()
            git('init','-q')
            p=root/'probe';p.write_text('original')
            git('add','probe');git('commit','-qm','fixture')
            sha=git('rev-parse','HEAD');tree=git('rev-parse','HEAD^{tree}')
            p.write_text('volatile working edit longer than original')
            self.assertEqual(snapshot(root,sha),(tree,1,8))
            with self.assertRaises(ValueError):snapshot(root,'HEAD')
            (root/'link').symlink_to(p);git('add','link');git('commit','-qm','unsafe archive shape')
            with self.assertRaises(ValueError):snapshot(root,git('rev-parse','HEAD'))
