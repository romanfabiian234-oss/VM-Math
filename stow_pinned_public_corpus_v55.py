"""Losslessly stow an idle verified public VM-Math corpus cache; no remote access."""
from argparse import ArgumentParser
import fcntl
import gzip
from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil
from time import process_time

from vm_math_result_cache import sync_directory

PINNED={
 'finqa':('FinQA-0f16e28-train.json','reports/neural-finqa-text-screen.json','source_hashes','train'),
 'finqa-dev':('FinQA-0f16e28-dev.json','reports/neural-finqa-text-screen.json','source_hashes','dev'),
 'finqa-test':('FinQA-0f16e28-test.json','reports/neural-finqa-text-screen.json','source_hashes','test'),
 'aqua':('AQuA-26b64ed-train.jsonl','reports/neural-aqua-closed-arithmetic.json','sources_sha256','train'),
}


def sha(path,compressed=False):
    with (gzip.open(path,'rb') if compressed else path.open('rb')) as f:
        return file_digest(f,'sha256').hexdigest()


def run(a):
    c=process_time()
    root=a.state.resolve()
    if root!=Path.cwd().parent/'vm-math-neural-state' or a.manifest.resolve().parent!=root:
        raise ValueError('wrong VM-Math project/state')
    candidates=[PINNED[x] for x in a.corpora]
    if len(set(a.corpora))!=len(a.corpora):
        raise ValueError('duplicate corpus')
    with (root/'paired-lease'/'owner.lock').open('rb') as fd:
        fcntl.flock(fd.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        q=json.loads((root/'paired-lease'/'queue.json').read_text())
        active=[j for j in json.loads(a.manifest.read_text())['jobs'] if q.get(j['id'],{}).get('status') not in ('complete','failed','expired')]
        if any(v['status']=='running' for v in q.values()):
            raise ValueError('an owned job is still active')
        before=shutil.disk_usage(root).free
        rows=[]
        for name,receipt,key,split in candidates:
            if any(name in arg for j in active for arg in j['args']):
                raise ValueError('unfinished job references this corpus')
            source=root/name; archive=root/(name+'.verified.gz')
            original,dest=(archive,source) if a.restore else (source,archive)
            tmp=dest.with_name(dest.name+'.tmp')
            if not original.is_file() or any(x.is_symlink() for x in (original,dest,tmp)) or dest.exists() or tmp.exists():
                raise ValueError('unexpected source topology')
            if original.stat().st_nlink!=1 or original.stat().st_size>100*2**20:
                raise ValueError('outside bounded corpus storage')
            expected=json.loads(Path(receipt).read_text())[key][split]
            if sha(original,a.restore)!=expected:
                raise ValueError('public corpus byte identity does not match receipt')
            info=dict(name=name,source_sha256=expected,origin_bytes=original.stat().st_size)
            if a.apply:
                try:
                    with tmp.open('xb') as out:
                        if a.restore:
                            with gzip.open(original,'rb') as inp:shutil.copyfileobj(inp,out,1024*1024)
                        else:
                            with original.open('rb') as inp,gzip.GzipFile(fileobj=out,mode='wb',filename='',mtime=0,compresslevel=1) as gz:
                                shutil.copyfileobj(inp,gz,1024*1024)
                        out.flush();os.fsync(out.fileno())
                    if sha(tmp,not a.restore)!=expected or (not a.restore and tmp.stat().st_size>=original.stat().st_size):
                        raise ValueError('exact readback not profitable, original kept')
                    os.link(tmp,dest)
                    tmp.unlink();sync_directory(root)
                    if sha(dest,not a.restore)!=expected or sha(original,a.restore)!=expected:
                        raise ValueError('installed archive or original changed')
                    info.update(destination_bytes=dest.stat().st_size,destination_sha256=sha(dest))
                    original.unlink();sync_directory(root)
                finally:
                    if tmp.is_file():tmp.unlink()
            rows.append(info)
        return dict(applied=a.apply,restored=a.restore,entries=rows,observed_free_before=before,
                    observed_free_after=shutil.disk_usage(root).free,cpu_seconds=process_time()-c)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--state',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--apply',action='store_true');p.add_argument('--restore',action='store_true')
    p.add_argument('corpora',nargs='+',choices=tuple(PINNED))
    print(json.dumps(run(p.parse_args()),sort_keys=True,allow_nan=False))
