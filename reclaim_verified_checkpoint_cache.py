"""Reclaim duplicate checkpoint cache space, never the verified checkpoint itself."""
from argparse import ArgumentParser
from collections import defaultdict
import fcntl
from hashlib import file_digest,sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
from time import process_time


def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").digest()


def report(repo,state,head,apply=False,min_bytes=70000):
    repo=repo.resolve()
    state=state.resolve()
    if repo==state or any(p in q.parents for p,q in ((repo,state),(state,repo))):
        raise ValueError("workspace checkout and cache must be separate directories")
    def git(*args):
        return subprocess.check_output(["git","-C",str(repo),*args])
    if git("rev-parse","HEAD").decode().strip()!=head or len(head)!=40:
        raise ValueError("expected verified checkout HEAD differs")
    path=state/"paired-lease"/"owner.lock"
    with path.open("rb") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX|fcntl.LOCK_NB)
        existing=defaultdict(list)
        verified={}
        for name in git("ls-tree","-r","--name-only",head,"checkpoints").decode().splitlines():
            p=repo/name
            if p.is_file() and not p.is_symlink() and p.stat().st_size>=min_bytes:
                existing[p.stat().st_size].append((name,p))
        before=shutil.disk_usage(state).free
        found=total=0
        for p in state.glob("*/*.npz"):
            if p.is_symlink() or p.parent.is_symlink() or not p.is_file():
                continue
            n=p.stat().st_size
            if n not in existing:
                continue
            d=digest(p)
            for name,target in existing[n]:
                if target not in verified:
                    wd=digest(target)
                    verified[target]=wd if wd==sha256(git("show",head+":"+name)).digest() else None
                if d!=verified[target]:
                    continue
                found+=1;total+=n
                if apply:
                    tmp=p.with_suffix(".cache-alias")
                    tmp.symlink_to(os.path.relpath(target,p.parent))
                    try:
                        if digest(tmp)!=d:
                            raise ValueError("replacement digest differs")
                        os.replace(tmp,p)
                    finally:
                        tmp.unlink(missing_ok=True)
                break
        free=shutil.disk_usage(state).free
        return dict(checked_commit=head,matched_copies=found,
                    duplicate_logical_bytes=total,applied=apply,
                    observed_filesystem_free_before=before,observed_filesystem_free_after=free)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--state",type=Path,required=True)
    p.add_argument("--head",required=True)
    p.add_argument("--apply",action="store_true")
    p.add_argument("--min-bytes",type=int,default=70000)
    a=p.parse_args()
    c=process_time()
    print(json.dumps(dict(**report(a.repo,a.state,a.head,a.apply,a.min_bytes),
                          cpu_seconds=process_time()-c),allow_nan=False))
