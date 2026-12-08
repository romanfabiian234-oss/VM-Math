"""Keep three exact immutable MathQA cache names using a single verified object."""
from argparse import ArgumentParser
from hashlib import file_digest
from pathlib import Path
from stat import S_IMODE
import fcntl
import json
import os
import shutil
from time import process_time

SOURCE_SHA256='7344f30456a7aef3176d4866cc953b35b41bec44eda6b00cdbcfde2876b2f07a'
NAMES=('source-catalog/mathqa-archive.zip','mathqa-pinned.zip','mathqa-original.zip')


def digest(p):
    with p.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def reclaim(root,do=False):
    r=root.resolve()
    with (r/'paired-lease'/'owner.lock').open('rb') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        paths=[r/p for p in NAMES]
        if any(not p.is_file() or p.is_symlink() or p.parent.is_symlink() or not p.resolve().is_relative_to(r) for p in paths):
            raise ValueError('must use only exact project cache files')
        meta=[p.stat() for p in paths]
        if any(m.st_size!=7302821 or m.st_dev!=meta[0].st_dev or S_IMODE(m.st_mode)!=S_IMODE(meta[0].st_mode) for m in meta):
            raise ValueError('source size, mode, or device differs')
        if any(digest(p)!=SOURCE_SHA256 for p in paths):
            raise ValueError('source SHA not identical and pinned; no changes')
        before=shutil.disk_usage(r).free
        for ix in (1,2):
            dst=paths[ix];st=meta[ix]
            if st.st_ino==meta[0].st_ino:continue
            if st.st_nlink!=1:raise ValueError('unexpected duplicate hardlink')
            if not do:continue
            tmp=dst.with_suffix('.verified-link.tmp')
            os.link(paths[0],tmp)
            try:
                now=dst.stat()
                if (st.st_ino,st.st_size,st.st_mtime_ns)!=(now.st_ino,now.st_size,now.st_mtime_ns) or digest(tmp)!=SOURCE_SHA256:
                    raise RuntimeError('source changed during replacement; original kept')
                os.replace(tmp,dst)
                d=os.open(dst.parent,os.O_DIRECTORY)
                try:os.fsync(d)
                finally:os.close(d)
            finally:tmp.unlink(missing_ok=True)
        if any(digest(p)!=SOURCE_SHA256 for p in paths):
            raise RuntimeError('three filenames must still read exact source bytes')
        return dict(source_sha256=SOURCE_SHA256,names=NAMES,original_mtime_ns=[m.st_mtime_ns for m in meta],
            inodes_before=len({m.st_ino for m in meta}),inodes_after=len({p.stat().st_ino for p in paths}),
            observed_free_before=before,observed_free_after=shutil.disk_usage(r).free,applied=do)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--apply',action='store_true')
    a=p.parse_args();c=process_time()
    print(json.dumps(dict(**reclaim(a.root,a.apply),cpu_seconds=process_time()-c),allow_nan=False))
