"""Read and restore exact, project-owned gzip result archives."""
import gzip
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


RESULT_LIMIT=2_000_000


def gzip_sibling(path):
    return path.with_name(path.name+'.gz')


def result_source(path):
    if path.is_file():
        return path
    archived=gzip_sibling(path)
    return archived if archived.is_file() and not archived.is_symlink() else None


def read_result_bytes(source,limit=RESULT_LIMIT):
    if source.stat().st_size>limit:raise ValueError('result exceeds size limit')
    reader=gzip.open if source.suffix=='.gz' else Path.open
    with reader(source,'rb') as f:
        raw=f.read(limit+1)
    if not 2<=len(raw)<=limit:raise ValueError('unexpected decompressed result length')
    return raw


def sync_directory(directory):
    fd=os.open(directory,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)


def exclusive_bytes(path,raw,mtime_ns):
    """Expose either a complete checked file or no new file."""
    tmp=None
    try:
        with NamedTemporaryFile(dir=path.parent,prefix='.vm-result-cache-',delete=False) as f:
            tmp=Path(f.name);f.write(raw);f.flush();os.fsync(f.fileno())
        os.utime(tmp,ns=(mtime_ns,mtime_ns))
        os.link(tmp,path)
        sync_directory(path.parent)
    finally:
        if tmp is not None:tmp.unlink(missing_ok=True)


def restore(path):
    if path.name!='result.json' or path.is_symlink() or path.parent.is_symlink():
        raise ValueError('not a project result target')
    archived=gzip_sibling(path)
    if archived.is_symlink():raise ValueError('archive symlink refused')
    raw=read_result_bytes(archived)
    exclusive_bytes(path,raw,archived.stat().st_mtime_ns)
