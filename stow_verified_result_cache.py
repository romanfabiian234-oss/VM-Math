"""Losslessly stow old, completed evaluation results already published in Git."""
import argparse
from collections import Counter
import fcntl
import gzip
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
from time import process_time,time

from vm_math_result_cache import (RESULT_LIMIT, exclusive_bytes, gzip_sibling,
                                  read_result_bytes, restore, sync_directory)


def run(a):
    repo=a.repo.resolve()
    state=a.state.resolve()
    def git(*args):
        return subprocess.check_output(['git','-C',str(repo),*args])
    if git('rev-parse','HEAD').decode().strip()!=a.head or len(a.head)!=40:
        raise ValueError('verified checkout HEAD differs')
    if state==repo or state in repo.parents or repo in state.parents:
        raise ValueError('project state and worktree must be distinct')
    with (state/'paired-lease'/'owner.lock').open('rb') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.restore is not None:
            if Path(a.restore).name!=a.restore or a.restore in ('.','..'):raise ValueError('invalid restore ID')
            dst=state/a.restore/'result.json'
            if not dst.resolve().is_relative_to(state):raise ValueError('restore target escapes state')
            restore(dst)
            return dict(restored=a.restore,sha256=sha256(dst.read_bytes()).hexdigest())
        ledger=json.loads((state/'paired-lease'/'queue.json').read_text())
        manifest=json.loads(a.manifest.read_text())
        protected={str((repo/Path(v)).resolve()) for j in manifest['jobs']
                   if ledger.get(j['id'],{}).get('status') in ('pending','running')
                   for v in j['args'] if v.endswith('/result.json')}
        tracked=set(git('ls-tree','-r','--name-only',a.head,'reports').decode().splitlines())
        before=shutil.disk_usage(state).free
        totals=Counter()
        identities=[]
        for j in manifest['jobs']:
            k=j['id'];x=ledger.get(k)
            path=state/k/'result.json'
            pub=f'reports/{k}.json.gz'
            if not x or x['status']!='complete' or x.get('finished_unix',time())>time()-1800:
                continue
            if not pub in tracked or j.get('resume_path') or path.is_symlink() or path.parent.is_symlink() or not path.is_file():
                continue
            if (not path.resolve().is_relative_to(state) or str(path.resolve()) in protected
                    or (repo/Path(j['expected'])).resolve()!=path.resolve()
                    or (path.parent/'resume.pt').is_file() or (path.parent/'weights.npz').is_file()):
                continue
            st=path.stat()
            if not a.minimum<=st.st_size<=RESULT_LIMIT or st.st_nlink!=1:continue
            if not x['started_unix']-2<=st.st_mtime<=x['finished_unix']+2:continue
            archived=gzip_sibling(path)
            if archived.exists() or archived.is_symlink():continue
            raw=path.read_bytes()
            z=git('show',a.head+':'+pub)
            # Only bound tracked artifacts proven equivalent to the project cache are stowed.
            import io
            if len(z)>RESULT_LIMIT:continue
            with gzip.GzipFile(fileobj=io.BytesIO(z)) as f:
                if f.read(RESULT_LIMIT+1)!=raw:continue
            if st.st_blocks*512-((len(z)+4095)//4096)*4096<8192:continue
            if a.apply:
                exclusive_bytes(archived,z,st.st_mtime_ns)
                if (read_result_bytes(archived)!=raw or path.read_bytes()!=raw
                        or archived.stat().st_mtime_ns!=st.st_mtime_ns
                        or path.stat().st_mtime_ns!=st.st_mtime_ns):
                    archived.unlink()
                    raise ValueError('archive equivalence or original timestamp changed')
                # Only the exact verified uncompressed cache copy is removed.
                path.unlink()
                sync_directory(path.parent)
            totals.update(stowed=1,original_blocks=st.st_blocks*512,compressed_bytes=len(z))
            identities.append((k,sha256(raw).hexdigest(),st.st_mtime_ns))
        fingerprint=sha256(json.dumps(identities,separators=(',',':')).encode()).hexdigest()
        return dict(checked_commit=a.head,applied=a.apply,**totals,identity_sha256=fingerprint,
                    observed_free_before=before,observed_free_after=shutil.disk_usage(state).free)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,required=True);p.add_argument('--state',type=Path,required=True)
    p.add_argument('--head',required=True);p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--minimum',type=int,default=32768)
    mode=p.add_mutually_exclusive_group();mode.add_argument('--apply',action='store_true');mode.add_argument('--restore')
    a=p.parse_args();c=process_time()
    print(json.dumps(dict(**run(a),cpu_seconds=process_time()-c),allow_nan=False))
