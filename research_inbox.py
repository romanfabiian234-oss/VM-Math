"""Durable ingress for executable, reviewed, local VM-Math proposals."""
import json
import os
from pathlib import Path
import re
import tempfile
import time

ID=re.compile(r'[a-z0-9][a-z0-9_-]{0,64}')

def verify(obj, name):
    if (not isinstance(obj,dict) or not ID.fullmatch(name) or obj.get('id')!=name
        or not isinstance(obj.get('hypothesis'),str) or not obj['hypothesis'].strip()
        or not isinstance(obj.get('jobs'),list) or not obj['jobs']):
        raise ValueError('invalid ready experiment')
    return obj

def validate_job_budget(job):
    bounds=dict(max_threads=(1,4),ram=(64,16000),seconds=(1,7200),timeout=(20,10800))
    for field,(lo,hi) in bounds.items():
        value=job.get(field)
        if type(value) is not int or not lo<=value<=hi:
            raise ValueError(f"invalid job budget: {field} requires an integer in [{lo},{hi}]")

def ready_files(inbox):
    if inbox is None:
        return []
    return sorted(Path(inbox).glob('*.ready.json'))

def packets(inbox):
    return [verify(json.loads(p.read_text()),p.name[:-len('.ready.json')]) for p in ready_files(inbox)]

def publish(source,inbox):
    obj=json.loads(source.read_text())
    obj=verify(obj,obj.get('id','') if isinstance(obj,dict) else '')
    for job in obj['jobs']:
        if not isinstance(job, dict):
            raise ValueError('invalid ready job')
        validate_job_budget(job)
        args = job.get('args', [])
        if not isinstance(args, list) or not all(isinstance(x, str) for x in args):
            raise ValueError('invalid ready job arguments')
        if any(x == '--threads' or x.startswith('--threads=') for x in args):
            raise ValueError('thread counts belong to the dispatcher')
    inbox.mkdir(parents=True,exist_ok=True)
    if "ready_unix" in obj:
        raise ValueError("ready_unix is assigned by the publisher")
    target=inbox/(obj['id']+'.ready.json')
    # Publish one whole immutable packet, even with another publisher or a crash.
    with tempfile.NamedTemporaryFile(dir=inbox,prefix='.draft-',delete=False) as f:
        temp=Path(f.name)
        f.write((json.dumps(dict(obj,ready_unix=time.time()),indent=2,sort_keys=True)+'\n').encode())
        f.flush();os.fsync(f.fileno())
    try:
        try:os.link(temp,target)
        except FileExistsError:
            prior=json.loads(target.read_text())
            prior.pop('ready_unix',None)
            if prior!=obj:
                raise ValueError('use a new ID for a changed proposal')
        fd=os.open(inbox,os.O_RDONLY)
        try:os.fsync(fd)
        finally:os.close(fd)
    finally:
        temp.unlink()
    return target

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path);p.add_argument('inbox',type=Path)
    a=p.parse_args()
    print(publish(a.source,a.inbox))
