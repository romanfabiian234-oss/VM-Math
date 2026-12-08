"""Full VM-Math test suite on a named immutable Git tree, not on editing files."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import resource
import shutil
import subprocess
import sys
import tarfile
import tempfile
from time import perf_counter,process_time

from experiment_queue import atomic

TARGET_MIB=1024


def snapshot(root,sha):
    if not re.fullmatch('[0-9a-f]{40}',sha):
        raise ValueError('require full verified Git commit ID')
    git=lambda *args:subprocess.check_output(('git',*args),cwd=root,timeout=25)
    if git('rev-parse','--verify',sha+'^{commit}').decode().strip()!=sha:
        raise ValueError('not a commit')
    tree=git('rev-parse',sha+'^{tree}').decode().strip()
    entries=git('ls-tree','-r','-l','-z',sha).split(b'\x00')
    paths=set();expected=0
    for row in filter(None,entries):
        meta,path=row.split(b'\t',1);mode,kind,_,length=meta.split()
        if mode not in (b'100644',b'100755') or kind!=b'blob' or path in paths:
            raise ValueError('only distinct regular tracked files can be tested')
        paths.add(path);expected+=int(length)
    if not paths or expected>TARGET_MIB*2**20:
        raise ValueError('snapshot size exceeds bound')
    return tree,len(paths),expected


def run(a):
    started,wall=process_time(),perf_counter()
    root=Path(__file__).resolve().parent
    tree,count,size=snapshot(root,a.commit)
    temp=Path(tempfile.gettempdir())
    if shutil.disk_usage(temp).free < size+256*2**20:
        raise ValueError('snapshot and temp safety reserve do not fit')
    env={k:v for k,v in os.environ.items() if k not in ('PYTHONPATH','PYTHONHOME','PYTHONSTARTUP')}
    env.update(PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    with tempfile.TemporaryDirectory(prefix='vm-immutable-tests-') as d:
        dest=Path(d); copied=0; files=0
        with subprocess.Popen(('git','archive','--format=tar',a.commit),cwd=root,stdout=subprocess.PIPE) as git:
            try:
                with tarfile.open(fileobj=git.stdout,mode='r|') as archive:
                    for entry in archive:
                        if not (entry.isfile() or entry.isdir()):
                            raise ValueError('non-regular member in immutable archive')
                        copied+=entry.size;files+=entry.isfile()
                        if copied>size or files>count:
                            raise ValueError('archive expanded beyond expected bound')
                        archive.extract(entry,dest,filter='data')
            finally:
                git.stdout.close()
            if git.wait(timeout=20)!=0:
                raise ValueError('git archive creation failed')
        if copied!=size or files!=count:raise ValueError('archive omitted tracked content')
        result=subprocess.run((sys.executable,'-m','unittest','discover','-s','tests','-q'),
            cwd=dest,env=env,capture_output=True,text=True,timeout=150)
    summary=chr(10).join((result.stdout,result.stderr)); match=re.search(r'Ran (\d+) tests in ([0-9.]+)s',summary)
    peak=resource.getrusage(resource.RUSAGE_CHILDREN);gate=(result.returncode==0 and match is not None and int(match[1])>0)
    report=dict(results=dict(commit=a.commit,tree=tree,files=count,tracked_bytes=size,tests=int(match[1]) if match else None,
            runner_wall_seconds=float(match[2]) if match else None,exit_status=result.returncode,
            normalized_output_sha256=sha256(summary.encode()).hexdigest(),
            command='python -m unittest discover -s tests -q (fresh git archive; no mutable files)'),
        gate=gate,cpu_seconds=process_time()-started+peak.ru_utime+peak.ru_stime,
        wall_seconds=perf_counter()-wall,child_peak_rss_mib=peak.ru_maxrss/1024)
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True);atomic(a.out,report)
    if not gate:
        print(summary)
        raise SystemExit(1)
    print(json.dumps(report))

if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('--commit',required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1);run(p.parse_args())
