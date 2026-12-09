"""Exact range-reduced trig quadrature on source-selected scalar test components."""
import argparse,hashlib,json,re,statistics,time
from fractions import Fraction as Q
from pathlib import Path
from functools import lru_cache
from audit_rocq_interval_documented_integral_v343 import PI,outward
from audit_flyspeck_elementary_box_v336 import trig0

BLOB="fc6f53353f53907c0101db69e50d0c03599915b8"
def cases(path):
    data=path.read_bytes()
    if hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()!=BLOB:raise ValueError("wrong authored source")
    s=data.decode()
    assert re.search(r"quadgk\(cos,\s*0,0\.7,1\)\[1\]",s)
    assert "quadgk(x -> sin(10x), 0,1)" in s
    assert "quadgk(x -> [cos(100x), sin(30x)], 0, 1)" in s
    return [("cos",1),("sin",10),("cos",100),("sin",30)]

@lru_cache(maxsize=4096)
def trig(t,x):
    # Any exact integer multiple of 2*pi is allowed. The approximate rational
    # is used only to pick an integer; the residual remains interval-valued.
    j=round(x/(PI[0]+PI[1]))
    a,b=sorted((x-2*j*PI[0],x-2*j*PI[1]))
    lo,hi=trig0(t,(a+b)/2);err=(b-a)/2
    return outward((max(Q(-1),lo-err),min(Q(1),hi+err)))

def reference(t,k):
    if t=="cos":a,b=trig("sin",Q(k));return a/k,b/k
    a,b=trig("cos",Q(k));return (1-b)/k,(1-a)/k

def verify(u,v,t=Q(1,1000)):
    return u[0]>=v[1]-t and u[1]<=v[0]+t
def calc(t,k,n,policy):
    x=y=Q(0);h=Q(1,n)
    err= Q(k,4*n*n) if policy=="first_derivative" else Q(k*k,24*n*n*n)
    for i in range(n):
        a,b=trig(t,k*h*(i+Q(1,2)))
        x+=h*a-err;y+=h*b+err
    return outward((x,y))
def audit(path):
    data=[]
    for t,k in cases(path):
        target=reference(t,k);row={}
        for mode in ("first_derivative","second_derivative"):
            for n in (4,8,16,32,64,128,256,512,1024):
                trig.cache_clear();trig0.cache_clear()
                start=time.process_time_ns()
                got=calc(t,k,n,mode);ok=verify(got,target)
                ms=(time.process_time_ns()-start)/1e6
                if ok:
                    assert calc(t,k,n,mode)==got
                    break
            runs=[]
            for _ in range(3):
                trig.cache_clear();trig0.cache_clear()
                start=time.process_time_ns();cycle=calc(t,k,n,mode)
                runs.append((time.process_time_ns()-start)/1e6)
                assert cycle==got
            row[mode]={"verified":ok,"boxes_final":n,"cpu_median_ms":statistics.median(runs),
                       "final_width":float(got[1]-got[0])}
        data.append(row)
    return dict(git_blob=BLOB,source_commit="2d8e05ebcd4083fc3b4d6293ddc46c56b6dd2f8c",
       source_groups=1,scalar_components=len(data),absolute_tolerance="1/1000",
       policy_counts={m:sum(x[m]["verified"] for x in data) for m in data[0]},
       anonymous_results=data,fit_admitted=False)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--threads",type=int,required=True)
    a=p.parse_args();assert a.threads==1
    assert trig("sin",Q(0))==(0,0)
    a.out.write_text(json.dumps(audit(a.source),indent=2,sort_keys=True)+"\n")
