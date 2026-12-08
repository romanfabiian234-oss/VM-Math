"""Losslessly compress inactive native snapshots, preserving all state and checksums."""
import argparse
from datetime import datetime
import fcntl
import gzip
from hashlib import sha256
import json
from pathlib import Path
import shutil
from time import process_time

from vm_math_result_cache import exclusive_bytes, sync_directory


LIMIT=16*2**20


def run(a):
    state=a.state.resolve();repo=a.repo.resolve()
    if state==repo or repo in state.parents or state in repo.parents:raise ValueError('separate state and worktree required')
    with (state/'paired-lease'/'owner.lock').open('rb') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        ledger=json.loads((state/'paired-lease'/'queue.json').read_text())
        jobs={j['id']:j for j in json.loads(a.manifest.read_text())['jobs']}
        active=[j for j in jobs.values() if ledger.get(j['id'],{}).get('status') in ('pending','running')]
        if any(v['status']=='running' for v in ledger.values()):raise ValueError('drain active checkpoint owners before stowing')
        if a.restore:
            k=a.restore
            if Path(k).name!=k or k not in ledger or ledger[k]['status']!='complete':raise ValueError('invalid restore job')
            p=state/k/'resume.pt';gz=p.with_name(p.name+'.gz');meta=gz.with_name(gz.name+'.json')
            if not p.resolve().is_relative_to(state) or any(i.is_symlink() for i in (p.parent,p,gz,meta)):
                raise ValueError('unsafe restore target')
            data=json.loads(meta.read_text())
            with gzip.open(gz,'rb') as f:raw=f.read(LIMIT+1)
            if len(raw)>LIMIT or len(raw)!=data['uncompressed_bytes'] or sha256(raw).hexdigest()!=data['uncompressed_sha256']:
                raise ValueError('archive checksum failed')
            exclusive_bytes(p,raw,data['mtime_ns'])
            return dict(restored=k,sha256=data['uncompressed_sha256'],bytes=len(raw))
        if not 1<=a.maximum<=60:raise ValueError('bound native archive size')
        minimum=getattr(a,'minimum_bytes',2_000_000)
        saving=getattr(a,'minimum_saving',131072)
        if minimum<262144 or saving<32768:raise ValueError('refusing tiny archival churn')
        cutoff=datetime.fromisoformat(a.finished_before.replace('Z','+00:00'))
        if cutoff.tzinfo is None:raise ValueError('cutoff must name a timezone')
        protect={i for j in active for i in j['needs']}
        paths={str((repo/Path(v)).resolve()) for j in active for v in j['args'] if 'resume.pt' in v or '../vm-math-neural-state/' in v}
        before=shutil.disk_usage(state).free
        rows=[]
        for k in sorted(jobs):
            if k in protect or len(rows)>=a.maximum:continue
            x=ledger.get(k,{})
            if x.get('status')!='complete' or x.get('finished_unix',float('inf'))>=cutoff.timestamp():continue
            p=state/k/'resume.pt';gz=p.with_name(p.name+'.gz');meta=gz.with_name(gz.name+'.json')
            rr=jobs[k].get('resume_path')
            if not rr or Path(rr).name!='resume.pt' or (repo/Path(rr)).resolve()!=p.resolve()                 or not p.is_file() or not p.resolve().is_relative_to(state)                 or any(i.is_symlink() for i in (p.parent,p,gz,meta)) or gz.exists() or meta.exists():continue
            if any(v==str(p.parent.resolve()) or v.startswith(str(p.parent.resolve())+'/') for v in paths):continue
            st=p.stat()
            if st.st_nlink!=1 or not minimum<=st.st_size<=LIMIT:continue
            raw=p.read_bytes()
            if not raw.startswith(b'PK\x03\x04'):continue
            compressed=gzip.compress(raw,compresslevel=1,mtime=0)
            if st.st_size-len(compressed)<saving:continue
            info=dict(id=k,uncompressed_bytes=len(raw),uncompressed_sha256=sha256(raw).hexdigest(),
                      compressed_bytes=len(compressed),compressed_sha256=sha256(compressed).hexdigest(),mtime_ns=st.st_mtime_ns)
            if a.apply:
                exclusive_bytes(gz,compressed,st.st_mtime_ns)
                with gzip.open(gz,'rb') as f:
                    if f.read(LIMIT+1)!=raw:raise ValueError('gzip readback differs; original kept')
                exclusive_bytes(meta,(json.dumps(info,sort_keys=True)+'\n').encode(),st.st_mtime_ns)
                now=p.stat()
                if (now.st_mtime_ns,now.st_size,now.st_ino)!=(st.st_mtime_ns,st.st_size,st.st_ino):
                    raise ValueError('live checkpoint changed; original kept')
                p.unlink();sync_directory(p.parent)
            rows.append(info)
        return dict(applied=a.apply,archived=len(rows),raw_bytes=sum(x['uncompressed_bytes'] for x in rows),
                    packed_bytes=sum(x['compressed_bytes'] for x in rows),
                    identity_sha256=sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest(),
                    observed_free_before=before,observed_free_after=shutil.disk_usage(state).free)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,required=True);p.add_argument('--state',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--minimum-bytes',type=int,default=2_000_000);p.add_argument('--minimum-saving',type=int,default=131072)
    p.add_argument('--finished-before',default='2026-12-08T17:30:00Z');p.add_argument('--maximum',type=int,default=60)
    mode=p.add_mutually_exclusive_group();mode.add_argument('--apply',action='store_true');mode.add_argument('--restore')
    a=p.parse_args();c=process_time()
    print(json.dumps(dict(**run(a),cpu_seconds=process_time()-c),allow_nan=False))
