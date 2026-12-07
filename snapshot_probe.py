"""Rebuild the recorded CPU prototype inside a clean package."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
from time import perf_counter


def command(args,cwd,env,check=True):
    return subprocess.run(args,cwd=cwd,env=env,text=True,capture_output=True,
                          check=check,timeout=50)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(root):
    t=perf_counter()
    env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
    head=command(['git','rev-parse','HEAD'],root,env).stdout.strip()
    with tempfile.TemporaryDirectory(prefix='vm-math-replay-') as tmp:
        dest=Path(tmp)
        archive,twin=dest/'model.tar.gz',dest/'copy.tar.gz'
        pack=['bash',str(root/'make-reproducible-snapshot.sh'),head]
        for f in (archive,twin):
            command([*pack,str(f)],root,env)
        first=archive.read_bytes()
        assert first==twin.read_bytes(), 'archives differ'
        assert command([*pack,str(archive)],root,env,check=False).returncode!=0
        assert first==archive.read_bytes(), 'existing archive was overwritten'
        replay=dest/'fresh'
        replay.mkdir()
        with tarfile.open(archive,'r:gz') as tar:
            assert not any(m.name.split('/')[0] in ('.git','.env','.codex') for m in tar)
            tar.extractall(replay,filter='data')
        demo=json.loads(command([sys.executable,'vm_math_exact_demo.py'],replay,env).stdout)
        assert demo['passed']==len(demo['cases'])
        c=command(['sha256sum','-c','checkpoints/SHA256SUMS'],replay,env)
        checks=sum(x.endswith(': OK') for x in c.stdout.splitlines())
        tr=dest/'trained.npz'
        rpt=dest/'train.json'
        args=[sys.executable,'train.py','--out',str(tr),'--report',str(rpt)]
        command(args,replay,env)
        stats=json.loads(rpt.read_text())
        expected=sha(replay/'checkpoints/recurrent.npz')
        compare=expected==sha(tr)
        if not compare:
            # Diagnostic only: distinguish altered learned tensors from ZIP metadata.
            import numpy as np
            with np.load(replay/'checkpoints/recurrent.npz',allow_pickle=False) as a, np.load(tr,allow_pickle=False) as b:
                tensor_equal=set(a.files)==set(b.files) and all(np.array_equal(a[k],b[k]) for k in a.files)
        else:
            tensor_equal=True
        return dict(pinned_source=head,archive_sha256=sha(archive),archive_bytes=len(first),
                    archives_byte_identical=True,protected_existing_archive=True,
                    v0_sha256_expected=expected,v0_sha256_rebuilt=sha(tr),
                    v0_bytes_equal=compare,v0_arrays_equal=tensor_equal,
                    v0_steps=stats['to_step'],parameters=stats['parameters'],
                    training_cpu_seconds=stats['cpu_seconds'],training_wall_seconds=stats['wall_seconds'],
                    training_rss_mib=stats['peak_rss_mib_linux'],cli_passed=demo['passed'],
                    npz_checks=checks,wall_seconds=perf_counter()-t)


if __name__=='__main__':
    print(json.dumps(run(Path(__file__).resolve().parent),indent=2))
