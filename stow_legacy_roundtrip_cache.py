"""Losslessly preserve completed old VM-Math round-trip copies or exact native bytes."""
import argparse
from datetime import datetime
from hashlib import sha256
import fcntl
import gzip
import json
from pathlib import Path
import re
import shutil
from time import process_time
import subprocess

from vm_math_result_cache import exclusive_bytes,sync_directory

LIMIT=8*2**20
NAME='portable-verified.pt'
MIN_SAVE=128*2**10


def fingerprint(raw):
    return sha256(raw).hexdigest()


def unpack(archive, meta):
    packed=archive.read_bytes()
    if len(packed)>LIMIT or len(packed)!=meta['compressed_bytes'] or fingerprint(packed)!=meta['compressed_sha256']:
        raise ValueError('compressed archive seal differs')
    with gzip.open(archive,'rb') as f: raw=f.read(LIMIT+1)
    if len(raw)>LIMIT or len(raw)!=meta['bytes'] or fingerprint(raw)!=meta['sha256']:
        raise ValueError('uncompressed archive seal differs')
    return raw


def audit(repo,state,manifest,head,ids,cutoff,apply=False,restore=False,historic_native=False):
    repo=repo.resolve();state=state.resolve()
    if repo==state or repo.parent!=state.parent or manifest.resolve().parent!=state:
        raise ValueError('separate sibling repository/state and local manifest required')
    if not re.fullmatch('[0-9a-f]{40}',head) or subprocess.check_output(
        ['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()!=head:
        raise ValueError('verified HEAD differs')
    if not ids or len(ids)>50 or len(set(ids))!=len(ids) or any(not re.fullmatch('[a-z0-9][a-z0-9-]{0,70}',i) for i in ids):
        raise ValueError('bounded, unique explicit job IDs required')
    if apply and restore: raise ValueError('choose archive or restore')
    if cutoff.tzinfo is None: raise ValueError('cutoff needs timezone')
    name='resume.pt' if historic_native else NAME
    with (state/'paired-lease'/'owner.lock').open('rb') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        ledger=json.loads((state/'paired-lease'/'queue.json').read_text())
        entries=json.loads(manifest.read_text())['jobs']
        if any(x['status']=='running' for x in ledger.values()):
            raise ValueError('queue must be drained')
        before=shutil.disk_usage(state).free
        rows=[]
        for i in ids:
            parent=state/i
            raw=parent/name; arc=parent/(name+'.gz'); info=parent/(name+'.gz.json')
            if not parent.is_dir() or any(p.is_symlink() for p in (parent,raw,arc,info)):
                raise ValueError('no symlinks in round-trip objects')
            if restore:
                meta=json.loads(info.read_text())
                if meta['id']!=i or bool(meta.get('historic_native'))!=historic_native:
                    raise ValueError('metadata points to another job or kind')
                exclusive_bytes(raw,unpack(arc,meta),meta['mtime_ns'])
                rows.append(meta)
                continue
            refs=[x for x in entries if i==x['id'] or i in x.get('needs',()) or
                  any('/'+i+'/' in a for a in x.get('args',()))]
            if any(ledger.get(x['id'],{}).get('status')!='complete' for x in refs):
                raise ValueError('live/unverified manifest path: '+i)
            result=parent/'result.json'
            if not result.is_file() or result.is_symlink() or not 2<=result.stat().st_size<=LIMIT:
                raise ValueError('bounded original training receipt required: '+i)
            training=json.loads(result.read_text())
            if historic_native:
                weights=parent/'weights.npz'
                resolved=weights.resolve()
                if (i in ledger or any(j['id']==i for j in refs) or
                    result.stat().st_mtime>=cutoff.timestamp() or training.get('steps',0)<100 or
                    not resolved.is_file() or not (resolved.is_relative_to(repo) or resolved.is_relative_to(state)) or
                    not 2<=resolved.stat().st_size<=LIMIT or
                    fingerprint(resolved.read_bytes())!=training.get('weights_sha256')):
                    raise ValueError('historic fit and its separately preserved weights must verify: '+i)
            else:
                if ledger.get(i,{}).get('status')!='complete' or not any(j['id']==i for j in refs):
                    raise ValueError('tracked completed fit required: '+i)
                native=[parent/'resume.pt', parent/'resume.pt.gz']
                if not any(p.is_file() and not p.is_symlink() for p in native) or 'config' not in training:
                    raise ValueError('no separate native snapshot and receipt: '+i)
            if not raw.is_file():continue
            if arc.exists() or info.exists():raise ValueError('existing archive must not be overwritten')
            st=raw.stat()
            if st.st_nlink!=1 or not (2**20<=st.st_size<=LIMIT) or st.st_mtime>=cutoff.timestamp():continue
            data=raw.read_bytes()
            if not data.startswith(b'PK\x03\x04'):raise ValueError('not a native round-trip snapshot')
            packed=gzip.compress(data,compresslevel=6,mtime=0)
            if st.st_blocks*512-((len(packed)+4095)//4096*4096)<MIN_SAVE:continue
            meta=dict(id=i,bytes=len(data),sha256=fingerprint(data),compressed_bytes=len(packed),
                      compressed_sha256=fingerprint(packed),mtime_ns=st.st_mtime_ns)
            if historic_native:meta['historic_native']=True
            if apply:
                exclusive_bytes(arc,packed,st.st_mtime_ns)
                if unpack(arc,meta)!=data:raise ValueError('archive readback differs; original kept')
                exclusive_bytes(info,(json.dumps(meta,sort_keys=True)+'\n').encode(),st.st_mtime_ns)
                now=raw.stat()
                if (now.st_mtime_ns,now.st_size,now.st_ino)!=(st.st_mtime_ns,st.st_size,st.st_ino):
                    raise ValueError('round-trip copy changed; original kept')
                raw.unlink();sync_directory(parent)
            rows.append(meta)
        return dict(applied=apply,restored=restore,checked_head=head,files=len(rows),
                    input_bytes=sum(m['bytes'] for m in rows),gzip_bytes=sum(m['compressed_bytes'] for m in rows),
                    fingerprints_sha256=fingerprint(json.dumps(rows,sort_keys=True).encode()),
                    observed_free_before=before,observed_free_after=shutil.disk_usage(state).free)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('repo','state','manifest'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--head',required=True);p.add_argument('--older-than',type=datetime.fromisoformat,required=True)
    p.add_argument('ids',nargs='+');p.add_argument('--historic-native',action='store_true')
    mode=p.add_mutually_exclusive_group();mode.add_argument('--apply',action='store_true');mode.add_argument('--restore',action='store_true')
    a=p.parse_args(); c=process_time()
    print(json.dumps(dict(**audit(a.repo,a.state,a.manifest,a.head,a.ids,a.older_than,a.apply,a.restore,a.historic_native),
                          cpu_seconds=process_time()-c),allow_nan=False))
