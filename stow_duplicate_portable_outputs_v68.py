"""Replace byte-identical immutable optimizer copies with exact hardlinks."""
from argparse import ArgumentParser
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
from time import process_time

SCOPES={'paired-final-goal-v61':('active','detached'),'lexical-calibrated-goal-v62':('active','detached'),
        'counterbalanced-recovered-v64':('active','detached'),'final-action-balanced-v57':('uniform','balanced'),
        'final-action-clause-v58':('local','global'),'final-action-probe-v55':('full','no-question','no-text')}


def seal(p):
    return sha256(p.read_bytes()).hexdigest()


def run(a):
    c=process_time();s=a.state.resolve()
    if s!=Path.cwd().parent/'vm-math-neural-state':
        raise ValueError("wrong VM-Math state")
    if len(set(a.scopes))!=len(a.scopes):raise ValueError("duplicate scope")
    with (s/'paired-lease'/'owner.lock').open('rb') as l:
        fcntl.flock(l.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        state=json.loads((s/'paired-lease'/'queue.json').read_text())
        if any(x['status']=='running' for x in state.values()):raise ValueError("do not modify active state")
        before=shutil.disk_usage(s).free;rows=[]
        for scope in a.scopes:
            verify=scope+'-checkpoint-verify'
            if state[verify]['status']!='complete':raise ValueError("portable roundtrip absent")
            base=s/verify; results=json.loads((base/'result.json').read_text())['results']
            for seed in (37,83):
                for arm in SCOPES[scope]:
                    fit=f'{scope}-fit-{arm}-{seed}'
                    if state[fit]['status']!='complete':raise ValueError("fit not terminal")
                    first=s/fit/'optimizer.npz'; alias=base/(fit+'-optimizer.npz')
                    if not first.is_file():
                        continue   # V55 produced its only portable copy during verification.
                    if any(q.is_symlink() or not q.is_file() or not q.resolve().is_relative_to(s) for q in (first,alias)):
                        raise ValueError("invalid bounded file path")
                    x,y=(q.stat() for q in (first,alias))
                    if x.st_dev!=y.st_dev or x.st_mode!=y.st_mode or x.st_size!=y.st_size or not 0<x.st_size<2_000_000:
                        raise ValueError("cannot deduplicate nonidentical file contract")
                    if x.st_ino==y.st_ino:continue
                    expect=results[fit]['optimizer_sha256']
                    fit_receipt=json.loads((first.parent/'result.json').read_text())
                    if not results[fit]['checkpoint_readback_exact'] or fit_receipt.get('optimizer_sha256')!=expect or seal(first)!=expect or seal(alias)!=expect:
                        raise ValueError("independent byte receipt differs")
                    if a.apply:
                        tmp=first.with_name(first.name+'.dedup-tmp')
                        os.link(alias,tmp,follow_symlinks=False)
                        try:
                            if seal(tmp)!=expect or first.stat().st_ino!=x.st_ino or alias.stat().st_ino!=y.st_ino:
                                raise ValueError("file changed before installation")
                            os.replace(tmp,first)
                            if first.stat().st_ino!=alias.stat().st_ino or seal(first)!=expect:
                                raise ValueError("verified alias not installed")
                        finally:
                            tmp.unlink(missing_ok=True)
                    rows.append(dict(fit=fit,sha256=expect,identical_bytes=x.st_size,reclaimed_allocated_if_last_link=x.st_blocks*512 if x.st_nlink==1 else 0))
        return dict(scopes=a.scopes,applied=a.apply,rows=rows,free_before=before,free_after=shutil.disk_usage(s).free,cpu_seconds=process_time()-c)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__);p.add_argument("--state",type=Path,required=True)
    p.add_argument("--apply",action="store_true");p.add_argument("scopes",nargs="+",choices=tuple(SCOPES))
    print(json.dumps(run(p.parse_args()),sort_keys=True,allow_nan=False))
