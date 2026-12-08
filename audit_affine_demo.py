"""Real CLI acceptance test with direct hand-calculated cases and bad input."""
import argparse
import json
import resource
import subprocess
import sys
from time import perf_counter


CASES=[
    {"start":17,"steps":[["add",14],["mul",0],["add",3],["div",2]]},
    {"start":30,"steps":[["mul",30],["sub",1]]},
    {"start":0,"steps":[["sub",1]]},
    {"start":9,"steps":[["mul",4],["div",4],["add",0]]},
    {"start":30,"steps":[["add",2],["mul",0],["sub",1],["add",1],["mul",30]]},
]
EXPECTED=[[0,0,3,17],[1,0],[30],[5,9,9],[1,0,30,0,0]]
INVALID=[
    ([{"start":2,"steps":[["div",0]]}],"division by zero"),
    ([{"start":True,"steps":[["mul",0]]}],"integer start"),
    ([{"start":-1,"steps":[["add",0]]}],"integer start"),
    ([{"start":31,"steps":[["add",0]]}],"integer start"),
    ([{"start":2,"steps":[["root",0]]}],"integer 0..30"),
    ([{"start":2,"steps":[["add",False]]}],"integer 0..30"),
    ([{"start":2,"steps":[["add",0]]*1025}],"1 to 1024 operations"),
]


def run(a):
    t=perf_counter()
    out={}
    for seed in (37,83):
        cmd=[sys.executable,"vm_math_affine_neural_demo.py","-","--seed",str(seed),"--trace","--threads",str(a.threads)]
        x=subprocess.run(cmd,input=json.dumps(CASES),text=True,capture_output=True,check=True,timeout=35)
        r=json.loads(x.stdout)
        if [z["trace"] for z in r["results"]]!=EXPECTED or len(r["results"])!=len(EXPECTED):
            raise ValueError("hand-calculated cases differed")
        out[str(seed)]=dict(file_sha256=r["archived_weights_sha256"],accepted=len(CASES),
                           compute_seconds=r["compute_seconds"],step_count=sum(map(len,EXPECTED)))
    bad=0
    for payload,msg in INVALID:
        x=subprocess.run(cmd,input=json.dumps(payload),text=True,capture_output=True,check=False,timeout=35)
        if x.returncode!=2 or x.stdout.strip() or msg not in x.stderr:
            raise ValueError("invalid input was not rejected without answer")
        bad+=1
    return dict(cases=out,rejections=bad,wall_seconds=perf_counter()-t,child_peak_rss_mib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss/1024)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--threads",type=int,choices=(1,2),default=2)
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
