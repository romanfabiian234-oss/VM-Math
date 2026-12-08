"""Byte-identical archival of VM-Math's verified native/portable resume comparison."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from struct import unpack_from
from time import process_time
from zipfile import ZipFile,ZIP_STORED
import fcntl
import gzip
import json
import os
import shutil

from vm_math_result_cache import exclusive_bytes,sync_directory


NATIVE='120a926c0ae87f3ec19ad9db964e18ff1c6f806f3ba93838facc15394b37b1c2'
PORTABLE='40d43dae14630ec433dd45544e6776bef82185b083cbf97b62b28b2c5264b9c7'
WEIGHT='c655bf094983dbc0133715fe34e873692d5626973552ade15af74275901f0b86'
LIMIT=8*2**20


def hash0(raw):
    return sha256(raw).hexdigest()


def spans(path,blob):
    with ZipFile(path) as z:
        for item in z.infolist():
            if item.compress_type!=ZIP_STORED or item.file_size<64:continue
            o=item.header_offset
            if blob[o:o+4]!=b'PK\x03\x04':raise ValueError('invalid ZIP header')
            name,extra=unpack_from('<HH',blob,o+26)
            start=o+30+name+extra;end=start+item.file_size
            slice_=blob[start:end]
            if slice_!=z.read(item):raise ValueError('physical ZIP span differs')
            yield start,end,slice_


def build(native,portable,raw,packed,mtime):
    by={}
    for a,b,data in spans(native,raw):
        by.setdefault(hash0(data),(a,b,data))
    cursor=0;entries=[];copied=0
    for a,b,data in sorted(spans(portable,packed)):
        if a<cursor:raise ValueError('overlapping ZIP tensors')
        match=by.get(hash0(data))
        if not match or data!=match[2]:continue
        if cursor<a:entries.append(packed[cursor:a].hex())
        entries.append([match[0],match[1]]);cursor=b;copied+=b-a
    if cursor<len(packed):entries.append(packed[cursor:].hex())
    return dict(schema='vm-math-portable-twin-lossless-v1',base_sha256=NATIVE,source_sha256=PORTABLE,source_bytes=len(packed),
        original_mtime_ns=mtime,entries=entries,reused_bytes=copied)


def replay(meta,raw):
    if (meta.get('schema')!='vm-math-portable-twin-lossless-v1' or meta.get('base_sha256')!=NATIVE or
        meta.get('source_sha256')!=PORTABLE or hash0(raw)!=NATIVE):
        raise ValueError('unverified delta identity')
    segments=[]
    for row in meta['entries']:
        if isinstance(row,str):segments.append(bytes.fromhex(row));continue
        a,b=row
        if type(a) is not int or type(b) is not int or not 0<=a<b<=len(raw):raise ValueError('invalid base range')
        segments.append(raw[a:b])
    result=b''.join(segments)
    if len(result)!=meta['source_bytes'] or len(result)>LIMIT or hash0(result)!=PORTABLE:
        raise ValueError('delta cannot recover original byte sequence')
    return result


def run(a):
    c=process_time();r=a.state.resolve(); q=r/'optimizer-portability-check'; pa=q/'portable'; na=q/'native'
    old=pa/'resume.pt';base=na/'resume.pt';delta=pa/'resume.delta.json.gz'
    wa=na/'weights.npz';wb=pa/'weights.npz'
    if any(x.is_symlink() for x in (q,pa,na,old,base,delta,wa,wb,a.manifest)):
        raise ValueError('unexpected path topology')
    if a.manifest.resolve().parent!=r:raise ValueError('manifest must share exact state')
    with (r/'paired-lease'/'owner.lock').open('rb') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        jobs=json.loads(a.manifest.read_text())['jobs']
        ledger=json.loads((r/'paired-lease'/'queue.json').read_text())
        if any(ledger.get(j['id'],{}).get('status')!='complete' and
               any('optimizer-portability-check/' in arg for arg in j['args']) for j in jobs):
            raise ValueError('an unfinished job references this comparison')
        base0=base.read_bytes()
        if not 0<len(base0)<=LIMIT or hash0(base0)!=NATIVE or any(hash0(v.read_bytes())!=WEIGHT for v in (wa,wb)):
            raise ValueError('comparison no longer has the listed verified sources')
        before=shutil.disk_usage(r).free
        if a.restore:
            with gzip.open(delta,'rb') as f:meta=json.loads(f.read(LIMIT+1))
            exclusive_bytes(old,replay(meta,base0),meta['original_mtime_ns'])
            return dict(restored=True,sha256=PORTABLE)
        compare=json.loads((q/'comparison.json').read_text())
        if not (compare.get('parameters_bitwise_equal') is True and compare.get('optimizer_bitwise_equal') is True and compare.get('history_equal') is True):
            raise ValueError('comparison not marked verified')
        st=old.stat();p=old.read_bytes()
        if not 0<len(p)<=LIMIT or st.st_nlink!=1 or hash0(p)!=PORTABLE:raise ValueError('wrong portable checkpoint')
        z=build(base,old,base0,p,st.st_mtime_ns)
        if replay(z,base0)!=p:raise ValueError('wrong reconstructed portable checkpoint')
        data=gzip.compress(json.dumps(z,sort_keys=True,separators=(',',':')).encode(),compresslevel=6,mtime=0)
        if len(p)-len(data)<2**20:raise ValueError('not materially smaller')
        if a.apply:
            exclusive_bytes(delta,data,st.st_mtime_ns)
            with gzip.open(delta,'rb') as f:
                if replay(json.loads(f.read(LIMIT+1)),base0)!=p:raise ValueError('on-disk archive differs')
            if old.read_bytes()!=p or base.read_bytes()!=base0:raise ValueError('originals changed; both kept')
            old.unlink();sync_directory(old.parent)
            if not os.path.samefile(wa,wb):
                if wb.stat().st_nlink!=1 or wa.stat().st_dev!=wb.stat().st_dev:raise ValueError('unexpected weight topology')
                tmp=wb.with_suffix('.weight-link.tmp')
                os.link(wa,tmp)
                try:
                    if hash0(tmp.read_bytes())!=WEIGHT or hash0(wb.read_bytes())!=WEIGHT:raise ValueError('weight bytes changed')
                    os.replace(tmp,wb);sync_directory(wb.parent)
                finally:tmp.unlink(missing_ok=True)
        return dict(applied=a.apply,base_sha256=NATIVE,portable_sha256=PORTABLE,deduplicated_weight_sha256=WEIGHT,
            exact_reconstruction=True,archive_bytes=len(data),reused_bytes=z['reused_bytes'],
            observed_free_before=before,observed_free_after=shutil.disk_usage(r).free,cpu_seconds=process_time()-c)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--state',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True)
    g=p.add_mutually_exclusive_group();g.add_argument('--apply',action='store_true');g.add_argument('--restore',action='store_true')
    print(json.dumps(run(p.parse_args()),allow_nan=False))
