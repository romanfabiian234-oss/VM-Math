"""Cost diagnostic: nearby exact roots do not require near-root seed endpoints."""
import argparse,hashlib,json,statistics,time
from fractions import Fraction as Q
from pathlib import Path

import audit_itp_mignotte_witness_jump_v356 as prior
from rational_sign import sturm,value
from audit_cgal_sturm_sparse_radius_v355 import terms,sparse_radius,trace


def coarse(p,r):
    n=len(p)-1
    if n<4 or n%2 or p[-1]!=1 or p[0]!=-2 or p[1]%4:
        return ()
    a=p[1]//4
    if a<2 or p[2]!=-2*a*a or any(p[3:-1]):
        return ()
    m=Q(1,a)
    t=(m/2,m,2*m)
    if not 0<t[0]<t[-1]<r:
        return ()
    u,w,z=(value(p,x) for x in t)
    return t if u<0<w and z<0 else ()


def audit(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==prior.SHA
    base=prior.guard
    rows=[]
    for n,t in ((16,32),(32,16),(32,32),(8,128)):
        a=2**t
        p=terms({0:-2,1:4*a,2:-2*a*a,n:1})
        r=sparse_radius(p)
        seq=sturm(p)
        assert coarse(p,r) and not coarse((-3,)+p[1:],r)
        measures={}
        for j in range(7):
            arms=[("bisect",trace,base),("tight",prior.jumped,base),("coarse",prior.jumped,coarse)]
            for key,fn,g in arms[j%3:]+arms[:j%3]:
                prior.guard=g
                start=time.process_time_ns()
                out,k,b=fn(seq,p,r)
                tms=(time.process_time_ns()-start)/1e6
                assert out is not None and len(out)==4
                rec=measures.setdefault(key,dict(splits=k,denominator_bits=b,times=[]))
                assert rec["splits"]==k and rec["denominator_bits"]==b
                rec["times"].append(tms)
        for k in measures:
            measures[k]["cpu_ms"]=statistics.median(measures[k].pop("times"))
        rows.append(dict(n=n,tau=t,**measures))
    prior.guard=base
    return dict(fit_admitted=False,panel_reused_for_debug_only=True,verified_cases=len(rows),
                medians_faster_than_bisection=sum(x["coarse"]["cpu_ms"]<x["bisect"]["cpu_ms"] for x in rows),
                medians_faster_than_tight=sum(x["coarse"]["cpu_ms"]<x["tight"]["cpu_ms"] for x in rows),
                repeats=7,results=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,required=True)
    a=p.parse_args();assert a.threads==1
    a.out.write_text(json.dumps(audit(a.source),indent=2,sort_keys=True)+"\n")
