"""Forecast an exact cluster bracket from coefficients and validate before use."""
import argparse,hashlib,json,statistics,time
from fractions import Fraction as Q
from pathlib import Path
from audit_cgal_sturm_sparse_radius_v355 import sparse_radius,terms,trace,CAP,EPS
from audit_lean_root_boundary_v354 import int_inf
from rational_sign import sturm,value,variation

SHA="9d8df8469bdab548aeb2f6b31103c27b4907f6ac955edee94d0c5ca17f990094"


def guard(p,r):
    n=len(p)-1
    if n<4 or n%2 or p[-1]!=1 or p[0]!=-2 or p[1]%4:
        return ()
    a=p[1]//4
    if a<2 or p[2]!=-2*a*a or any(p[3:-1]):
        return ()
    m=Q(1,a)
    h=Q(1,a**(n//2+1))
    points=(m-h,m,m+h)
    if not (-r<points[0]<points[-1]<r) or 2*h>EPS:
        return ()
    if not value(p,points[0])<0<value(p,points[1]) or not value(p,points[2])<0:
        return ()
    return points


def jumped(seq,p,r):
    pts=guard(p,r)
    if not pts:
        return trace(seq,p,r)
    x=(-r,*pts,r)
    v=[variation(seq,z,homogeneous=True) for z in x]
    if v[1]-v[2]!=1 or v[2]-v[3]!=1 or not all(a>=b for a,b in zip(v,v[1:])):
        return trace(seq,p,r)
    assert v[0]==int_inf(seq,-1) and v[-1]==int_inf(seq,1)
    assert value(p,-r) and value(p,r)
    stack=list(reversed(tuple(zip(x,x[1:],v,v[1:]))))
    out=[]
    nodes=3 # charge all three new seed splits
    depth=0
    while stack:
        l,u,a,b=stack.pop()
        if a==b:
            continue
        if a-b==1 and u-l<=EPS:
            out.append((l,u))
            depth=max(depth,l.denominator.bit_length(),u.denominator.bit_length())
            continue
        nodes+=1
        if nodes>CAP:
            return None,nodes-1,depth
        m=(l+u)/2
        c=variation(seq,m,homogeneous=True)
        assert a>=c>=b
        stack.extend(((m,u,c,b),(l,m,a,c)))
    assert len(out)==int_inf(seq,-1)-int_inf(seq,1)
    assert all(variation(seq,l)-variation(seq,u)==1 for l,u in out)
    assert all(a[1]<=b[0] for a,b in zip(out,out[1:]))
    return tuple(out),nodes,depth


def audit(path):
    raw=path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==SHA
    s=raw.decode()
    params=((16,32),(32,16),(32,32),(8,128))
    assert all(f'M_{{{n},{t}}}' in s for n,t in params) and "Mignotte-type polynomials" in s
    rows=[]
    for n,t in params:
        a=2**t
        p=terms({0:-2,1:4*a,2:-2*a*a,n:1})
        radius=sparse_radius(p)
        assert guard(p,radius)
        assert not guard((-3,)+p[1:],radius)
        # Independent analytic total: on the negative ray Descartes gives
        # one sign variation and continuity from + to -. On the positive
        # ray Descartes gives at most 3 counted with multiplicity. Three
        # disjoint sign-change intervals certify that all 3 exist.
        xs=(Q(0),Q(1,a),Q(2,a),radius)
        vals=[value(p,x) for x in xs]
        assert vals[0]<0<vals[1] and vals[2]<0<vals[3] and value(p,-radius)>0
        seq=sturm(p)
        assert int_inf(seq,-1)-int_inf(seq,1)==4
        details={}
        for i in range(5):
            modes=(("bisect",trace),("guarded_jump",jumped))
            for k,func in modes if i%2==0 else modes[::-1]:
                start=time.process_time_ns()
                found,steps,bits=func(seq,p,radius)
                elapsed=(time.process_time_ns()-start)/1e6
                v=details.setdefault(k,dict(verified=found is not None and len(found)==4,
                                             splits=steps,denominator_bits=bits,times=[]))
                assert (v["verified"],v["splits"],v["denominator_bits"])==(found is not None and len(found)==4,steps,bits)
                v["times"].append(elapsed)
        for v in details.values():
            v["median_cpu_ms"]=statistics.median(v.pop("times"))
        rows.append(dict(n=n,tau=t,independent_analytic_count=4,**details))
    return dict(sha256=SHA,results=rows,source_family_count=1,
                verified_bisect=sum(x["bisect"]["verified"] for x in rows),
                verified_jump=sum(x["guarded_jump"]["verified"] for x in rows),
                shared_split_cap=CAP,precision=str(EPS),repetitions=5,fit_admitted=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,required=True)
    a=p.parse_args();assert a.threads==1
    a.out.write_text(json.dumps(audit(a.source),indent=2,sort_keys=True)+"\n")
