"""Archive verified older restored checkpoint copies by reference to native bytes."""
from argparse import ArgumentParser
from datetime import datetime
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import process_time
import fcntl
import gzip
import json
import re
import shutil

from stow_verified_portability_twin import spans
from vm_math_result_cache import exclusive_bytes,sync_directory

LIMIT=8*2**20
NAMES={'typed-quantities':'verified-portable.pt','paired-domain':'portable-restored.pt',
       'paired-context-split':'restored.pt','trajectory-prefix':'restored.pt'}


def digest(b):
    return sha256(b).hexdigest()


def read_bounded(p):
    if p.is_symlink() or not p.is_file() or not 0<p.stat().st_size<=LIMIT:
        raise ValueError('bad bounded archive path')
    return p.read_bytes()


def unpack(meta,base):
    if meta.get('schema')!='vm-math-exact-restoration-copy-v1' or digest(base)!=meta['base_sha256']:
        raise ValueError('wrong native identity')
    result=bytearray()
    for v in meta['entries']:
        if isinstance(v,str):result.extend(bytes.fromhex(v))
        elif isinstance(v,list) and len(v)==2 and all(type(i) is int for i in v) and 0<=v[0]<v[1]<=len(base):
            result.extend(base[v[0]:v[1]])
        else:raise ValueError('out-of-range native segment')
        if len(result)>LIMIT:raise ValueError('archive exceeds original bounded size')
    b=bytes(result)
    if len(b)!=meta['archived_size'] or digest(b)!=meta['archived_sha256']:raise ValueError('restored bytes differ')
    return b


def create(raw,base):
    samples={}
    for i,j,b in spans(BytesIO(base),base):
        samples.setdefault(digest(b),(i,j,b))
    out=[];prev=reused=0
    for i,j,b in sorted(spans(BytesIO(raw),raw)):
        v=samples.get(digest(b))
        if v is None or b!=v[2]:continue
        if i<prev:raise ValueError('overlapping raw slices')
        if i>prev:out.append(raw[prev:i].hex())
        out.append([v[0],v[1]])
        prev=j;reused+=j-i
    if prev<len(raw):out.append(raw[prev:].hex())
    return out,reused


def run(a):
    c=process_time();root=a.state.resolve();cutoff=a.older_than
    if cutoff.tzinfo is None or a.manifest.resolve().parent!=root or not 1<=len(a.ids)<=16 or len(set(a.ids))!=len(a.ids):
        raise ValueError('invalid owned state/cutoff/explicit IDs')
    receipts=[]
    with (root/'paired-lease'/'owner.lock').open('rb') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ledger=json.loads((root/'paired-lease'/'queue.json').read_text())
        jobs=json.loads(a.manifest.read_text())['jobs']
        before=shutil.disk_usage(root).free
        for name in a.ids:
            prefix=next((k for k in NAMES if name.startswith(k)),None)
            if not prefix or not re.fullmatch('[a-z0-9][a-z0-9-]{0,70}',name):raise ValueError('unapproved cache namespace')
            if any(j['id']==name and ledger.get(name,{}).get('status')!='complete' or
                   (ledger.get(j['id'],{}).get('status')!='complete' and
                    (name in j.get('needs',()) or any('/'+name+'/' in s for s in j['args']))) for j in jobs):
                raise ValueError('an unfinished job references this checkpoint, archive unchanged')
            d=root/name;src=d/NAMES[prefix];delta=d/(src.name+'.delta.gz')
            if d.is_symlink() or not d.is_dir() or src.is_symlink() or delta.is_symlink():
                raise ValueError('unexpected checkpoint topology')
            b=d/'resume.pt.gz'; info=b.with_name(b.name+'.json'); packed=read_bounded(b)
            summary=json.loads(read_bounded(info))
            if digest(packed)!=summary['compressed_sha256']:raise ValueError('native gzip sealed bytes differ')
            with gzip.open(b,'rb') as f:base=f.read(LIMIT+1)
            if 'uncompressed_sha256' in summary:
                expected_raw=(summary.get('uncompressed_sha256'),summary.get('uncompressed_bytes'))
            elif summary.get('historic_native') is True and summary.get('id')==name:
                expected_raw=(summary.get('sha256'),summary.get('bytes'))
            else:
                raise ValueError('unknown native archive receipt format')
            if len(base)>LIMIT or (digest(base),len(base))!=expected_raw:
                raise ValueError('native raw archive differs')
            if a.restore:
                with gzip.open(delta,'rb') as f:meta=json.loads(f.read(LIMIT+1))
                if meta['source_name']!=src.name or meta['id']!=name:raise ValueError('wrong receipt location')
                exclusive_bytes(src,unpack(meta,base),meta['mtime_ns'])
                receipts.append(dict(id=name,restore_sha256=meta['archived_sha256']))
                continue
            raw=read_bounded(src);st=src.stat()
            if st.st_mtime>=cutoff.timestamp() or st.st_nlink!=1 or delta.exists():raise ValueError('candidate not isolated historic copy')
            if not (d/'result.json').is_file():raise ValueError('missing fit receipt')
            entries,reused=create(raw,base)
            if reused<.95*len(raw):raise ValueError('restoration file not predominantly exact native blocks')
            meta=dict(schema='vm-math-exact-restoration-copy-v1',id=name,source_name=src.name,mtime_ns=st.st_mtime_ns,
                archived_sha256=digest(raw),archived_size=len(raw),base_sha256=digest(base),entries=entries)
            if unpack(meta,base)!=raw:raise ValueError('wrong exact restore check')
            data=gzip.compress(json.dumps(meta,separators=(',',':'),sort_keys=True).encode(),mtime=0)
            if a.apply:
                exclusive_bytes(delta,data,st.st_mtime_ns)
                with gzip.open(delta,'rb') as f:
                    if unpack(json.loads(f.read(LIMIT+1)),base)!=raw:raise ValueError('on-disk restore differs')
                if src.read_bytes()!=raw or b.read_bytes()!=packed:raise ValueError('original changed; original kept')
                src.unlink();sync_directory(src.parent)
            receipts.append(dict(id=name,archived_sha256=meta['archived_sha256'],base_sha256=meta['base_sha256'],
                bytes=len(raw),reused=reused,compressed=len(data)))
        return dict(applied=a.apply,restored=a.restore,files=len(receipts),receipts=receipts,
                    observed_free_before=before,observed_free_after=shutil.disk_usage(root).free,cpu_seconds=process_time()-c)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--state',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--older-than',type=datetime.fromisoformat,required=True)
    p.add_argument('ids',nargs='+');g=p.add_mutually_exclusive_group();g.add_argument('--apply',action='store_true');g.add_argument('--restore',action='store_true')
    print(json.dumps(run(p.parse_args()),allow_nan=False))
