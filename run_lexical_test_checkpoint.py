import argparse
import json
from pathlib import Path
import re
import resource
import subprocess
import sys
from time import perf_counter

p=argparse.ArgumentParser()
p.add_argument("--out",type=Path,required=True)
p.add_argument("--threads",type=int,required=True)
a=p.parse_args();a.out.parent.mkdir(parents=True,exist_ok=True)
t=perf_counter()
q=subprocess.run([sys.executable,"-m","unittest","discover","-s","tests"],capture_output=True,text=True,check=False)
x=resource.getrusage(resource.RUSAGE_CHILDREN)
log=q.stdout+q.stderr
a.out.with_name("unittest.log").write_text(log)
match=re.search(r"Ran (\d+) tests?",log)
if q.returncode or match is None:
    print(log);raise SystemExit(q.returncode or 1)
r=dict(test_count=int(match[1]),exit=0,cpu_seconds=x.ru_utime+x.ru_stime,wall_seconds=perf_counter()-t)
tmp=a.out.with_suffix(".tmp");tmp.write_text(json.dumps(r,indent=2)+"\n");tmp.replace(a.out)
print(json.dumps(r))
