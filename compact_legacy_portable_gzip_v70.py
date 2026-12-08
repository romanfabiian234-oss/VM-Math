"""Losslessly represent cold gzip roundtrip copies as exact native-checkpoint ZIP ranges."""
from argparse import ArgumentParser
import fcntl
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
from time import process_time

from stow_exact_restoration_copies import create,unpack
from vm_math_result_cache import exclusive_bytes,sync_directory

LIMIT=8*2**20
ALLOWED=re.compile(r'(?:(?:language-(?:no-warmup|warmup)|authentic-rationale|cross-op-contrast|goal-tree|latent-value|proof-schedule|quantity-context|typed-surface-train|step-memory|reachable-pointer|sibling-goal-fit)-[a-z0-9-]+)\Z')


def sha(x):
    return sha256(x).hexdigest()


def open_native(p):
    b=p.read_bytes();m=json.loads(p.with_name(p.name+'.json').read_text())
    z=gzip.decompress(b)
    if len(z)>LIMIT or len(b)!=m['compressed_bytes'] or sha(b)!=m['compressed_sha256'] or len(z)!=m.get('bytes',m.get('uncompressed_bytes')) or sha(z)!=m.get('sha256',m.get('uncompressed_sha256')):
        raise ValueError('historic gzip receipt mismatch')
    return b,z,m


def run(a):
    c=process_time();root=a.state.resolve()
    if root!=Path.cwd().parent/'vm-math-neural-state' or len(a.ids)>12 or len(set(a.ids))!=len(a.ids):
        raise ValueError('outside bounded cold-snapshot scope')
    with (root/'paired-lease'/'owner.lock').open('rb') as fd:
        fcntl.flock(fd.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        q=json.loads((root/'paired-lease'/'queue.json').read_text())
        if any(x['status']=='running' for x in q.values()):raise ValueError('wait for the owner to drain')
        m=json.loads((root/'active-queue-paired.json').read_text())
        before=shutil.disk_usage(root).free;rows=[]
        for k in a.ids:
            if not ALLOWED.fullmatch(k) or any(q.get(x['id'],{}).get('status') not in ('complete','failed','expired') and
               (k in x.get('needs',[]) or any('/'+k+'/' in p for p in x['args'])) for x in m['jobs']):
                raise ValueError('not an authorised idle historic target')
            d=root/k;p=d/'portable-verified.pt.gz';b=d/'resume.pt.gz';o=d/'portable-verified.pt.gz.delta.gz'
            for f in (d,p,b,o,p.with_name(p.name+'.json'),b.with_name(b.name+'.json')):
                if f.is_symlink():raise ValueError('unexpected alias')
            if not (d/'result.json').is_file() or not b.is_file():raise ValueError('missing prior result/native archive')
            _,base,nm=open_native(b)
            if nm['id']!=k or not (nm.get('historic_native') or 'uncompressed_sha256' in nm):raise ValueError('not a known native fit')
            pm=json.loads(p.with_name(p.name+'.json').read_text())
            if pm['id']!=k or pm.get('historic_native'):raise ValueError('not a matched portability receipt')
            if a.restore:
                if p.exists():raise FileExistsError(p)
                note=json.loads(gzip.decompress(o.read_bytes()))
                raw=unpack(note,base); reconstructed=gzip.compress(raw,compresslevel=6,mtime=0)
                if len(reconstructed)!=pm['compressed_bytes'] or sha(reconstructed)!=pm['compressed_sha256']:
                    raise ValueError('exact original gzip envelope differs')
                exclusive_bytes(p,reconstructed,pm['mtime_ns'])
                rows.append(dict(id=k,restored=True));continue
            if not p.is_file() or p.stat().st_nlink!=1 or o.exists():raise ValueError('not an isolated historical archive')
            packed,raw,_=open_native(p)
            if gzip.compress(raw,compresslevel=6,mtime=0)!=packed:
                raise ValueError('compressed original has different byte encoding, kept')
            entries,reused=create(raw,base)
            if reused<.95*len(raw):raise ValueError('not enough exact native byte ranges, kept')
            note=dict(schema='vm-math-exact-restoration-copy-v1',id=k,mtime_ns=pm['mtime_ns'],
                 archived_sha256=sha(raw),archived_size=len(raw),base_sha256=sha(base),entries=entries)
            blob=gzip.compress(json.dumps(note,separators=(',',':'),sort_keys=True).encode(),mtime=0)
            if len(blob)>200_000 or gzip.compress(unpack(note,base),compresslevel=6,mtime=0)!=packed:
                raise ValueError('full round-trip verification failed')
            if a.apply:
                exclusive_bytes(o,blob,pm['mtime_ns'])
                note2=json.loads(gzip.decompress(o.read_bytes()))
                if gzip.compress(unpack(note2,base),compresslevel=6,mtime=0)!=p.read_bytes() or sha(p.read_bytes())!=pm['compressed_sha256']:
                    raise ValueError('installed delta does not restore original gzip')
                p.unlink();sync_directory(d)
            rows.append(dict(id=k,raw_sha256=pm['sha256'],old_gzip_sha256=pm['compressed_sha256'],
                   original_gzip_size=len(packed),delta_size=len(blob),native_reused_bytes=reused))
        return dict(rows=rows,applied=a.apply,restored=a.restore,free_before=before,free_after=shutil.disk_usage(root).free,
                    cpu_seconds=process_time()-c)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('--state',type=Path,required=True);p.add_argument('ids',nargs='+')
    g=p.add_mutually_exclusive_group();g.add_argument('--apply',action='store_true');g.add_argument('--restore',action='store_true')
    print(json.dumps(run(p.parse_args()),sort_keys=True,allow_nan=False))
