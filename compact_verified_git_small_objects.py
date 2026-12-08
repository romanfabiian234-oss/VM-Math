"""Losslessly pack small Git cache objects within a bounded scratch budget."""
from argparse import ArgumentParser
from hashlib import file_digest,sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter,process_time
import fcntl
import json
import os
import re
import shutil
import subprocess


def git(*a,data=None):
    return subprocess.check_output(['git',*a],input=data,text=True).strip()


def hash_file(path):
    with path.open('rb') as f:return file_digest(f,'sha256').hexdigest()


def index_ids(path):
    return {line.split(' ',1)[0] for line in git('verify-pack','-v',str(path)).splitlines()
            if re.fullmatch('[0-9a-f]{40}',line.split(' ',1)[0])}


def signature(ids):
    s=git('cat-file','--batch-check',data='\n'.join(ids)+'\n')
    if [v.split(' ')[0] for v in s.splitlines()]!=ids or 'missing' in s:raise ValueError('wrong Git object inventory')
    return sha256(s.encode()).hexdigest()


def run(a):
    c,w=process_time(),perf_counter()
    if Path(git('rev-parse','--show-toplevel')).resolve()!=Path.cwd().resolve() or git('rev-parse','HEAD')!=a.head:
        raise ValueError('run from the exact verified project HEAD')
    if not 100<=a.limit<=3000:raise ValueError('bounded cache packing')
    root=Path('.git/objects'); state=a.state.resolve()
    if state.parent!=Path.cwd().parent.resolve() or not (root/'pack').is_dir():
        raise ValueError('project and lease must be exact siblings')
    with (state/'paired-lease'/'owner.lock').open('rb') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        refs=git('show-ref');status=git('status','--porcelain=v1')
        if git('prune-packed','-n'):
            raise ValueError('remove already-proven packed copies first, expected zero pending')
        rows=[]
        for p in sorted(root.glob('[0-9a-f][0-9a-f]/*')):
            if p.is_symlink() or p.parent.is_symlink() or not p.is_file() or not re.fullmatch('[0-9a-f]{38}',p.name):
                continue
            s=p.stat()
            if not 1<=s.st_size<=8192 or s.st_nlink!=1:continue
            rows.append((p.parent.name+p.name,s.st_blocks*512,s.st_size))
        rows=sorted(rows,key=lambda u:(u[1]-u[2],u[0]),reverse=True)[:a.limit]
        if len(rows)<100:raise ValueError('insufficient verified small objects')
        ids=[row[0] for row in rows]
        before=shutil.disk_usage(root).free
        identity=signature(ids)
        with TemporaryDirectory(prefix='vm-git-pack-verified-') as d:
            temp=Path(d)
            staged_pack=temp/'payload.pack';staged_index=temp/'payload.idx'
            with staged_pack.open('xb') as out:
                subprocess.run(['git','pack-objects','--window=0','--depth=0','--compression=6','--stdout'],
                    input=('\n'.join(ids)+'\n').encode(),stdout=out,check=True)
            pid=git('index-pack','-o',str(staged_index),str(staged_pack))
            if not re.fullmatch('[0-9a-f]{40}',pid):raise ValueError('malformed pack identity')
            inputs=[temp/f'pack-{pid}.{ext}' for ext in ('pack','idx')]
            staged_pack.rename(inputs[0]);staged_index.rename(inputs[1])
            if index_ids(inputs[1])!=set(ids):raise ValueError('temporary pack does not contain exactly the selected objects')
            total=sum(x.stat().st_size for x in inputs);physical=sum(row[1] for row in rows)
            if total>8*2**20 or physical-total<1*2**20:raise ValueError('insufficient safe bounded savings')
            if a.apply:
                for src in inputs:
                    tmp=root/'pack'/('.'+src.name+'.staging')
                    dst=root/'pack'/src.name
                    if dst.exists():raise FileExistsError(dst)
                    with src.open('rb') as f,tmp.open('xb') as g:
                        shutil.copyfileobj(f,g);g.flush();os.fsync(g.fileno())
                    if hash_file(tmp)!=hash_file(src):raise ValueError('copied pack checksum differs')
                    os.replace(tmp,dst)
                if index_ids(root/'pack'/inputs[1].name)!=set(ids):raise ValueError('accessible pack differs')
                if signature(ids)!=identity:raise ValueError('object receipt differs before share removal')
                git('prune-packed')
                if signature(ids)!=identity or git('prune-packed','-n'):raise ValueError('reachable exact bytes changed')
        if git('rev-parse','HEAD')!=a.head or git('show-ref')!=refs or git('status','--porcelain=v1')!=status:
            raise ValueError('unexpected Git state change')
        after=shutil.disk_usage(root).free
        return dict(proved_objects=len(rows),object_receipt_sha256=identity,unpacked_allocated_bytes=physical,
                    new_pack_and_index_bytes=total,applied=a.apply,head=a.head,refs_and_worktree_unchanged=True,
                    observed_free_before=before,observed_free_after=after,cpu_seconds=process_time()-c,
                    wall_seconds=perf_counter()-w)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--state',type=Path,required=True);p.add_argument('--head',required=True)
    p.add_argument('--limit',type=int,default=2500);p.add_argument('--apply',action='store_true')
    print(json.dumps(run(p.parse_args()),allow_nan=False))
