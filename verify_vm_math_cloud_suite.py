"""Run the full local acceptance suite with explicit process resource evidence."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
import resource
import subprocess
import sys
from time import perf_counter,process_time


def run(a):
    start, wall=process_time(),perf_counter()
    r=subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-q"],capture_output=True,text=True,timeout=150)
    summary=chr(10).join((r.stdout,r.stderr))
    match=re.search(r"Ran (\d+) tests in ([0-9.]+)s",summary)
    peak=resource.getrusage(resource.RUSAGE_CHILDREN)
    z=dict(results={"tests":int(match[1]) if match else None,"runner_wall_seconds":float(match[2]) if match else None,
                    "exit_status":r.returncode,"output_sha256":sha256(summary.encode()).hexdigest(),
                    "command":"python -m unittest discover -s tests -q"},
           gate=(r.returncode==0 and match is not None and int(match[1])>0),
           cpu_seconds=process_time()-start+peak.ru_utime+peak.ru_stime,
           wall_seconds=perf_counter()-wall, child_peak_rss_mib=peak.ru_maxrss/1024)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    p=a.out.with_suffix(".tmp");p.write_text(json.dumps(z,indent=2,allow_nan=False)+"\n");p.replace(a.out)
    if not z["gate"]:
        print(summary);raise SystemExit(1)
    print(json.dumps(z))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",choices=(1,),type=int,default=1)
    run(p.parse_args())
