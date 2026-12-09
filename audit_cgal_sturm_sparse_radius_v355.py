"""Exact root brackets for pre-existing, ill-conditioned sparse CGAL fixtures."""
import argparse
import hashlib
import json
import time
from fractions import Fraction as Q
from pathlib import Path

from rational_sign import degree_bound, multiply, sturm
from rational_sign import value, variation
from audit_lean_root_boundary_v354 import int_inf

BLOB="ce3d7b3fda1240fb7f0b70aef7355357c4bb4595"
REF="08b27d3db14039d926c3a89d12955aa28fd55171"
EPS=Q(1,2**20)
CAP=2048


def terms(items):
    p=[0]*(1+max(items))
    for j,a in items.items():
        p[j]=a
    return tuple(p)


def plus(a,b):
    s=[0]*max(len(a),len(b))
    for p in (a,b):
        for i,v in enumerate(p):
            s[i]+=v
    return tuple(s)


def sparse_radius(p):
    n=len(p)-1
    m=Q(1)
    while any(abs(v)>abs(p[-1])*m**(n-j) for j,v in enumerate(p[:-1])):
        m*=2
    # At |x|>=2*m the sum of relative lower terms is at most
    # sum_{j=0}^{n-1} 2^{-(n-j)} < 1.
    return 2*m


def trace(seq, p, radius):
    a,b=-radius,radius
    assert value(p,a) and value(p,b)
    s,t=(variation(seq,z,homogeneous=True) for z in (a,b))
    assert s==int_inf(seq,-1) and t==int_inf(seq,1)
    stack=[(a,b,s,t)]
    out=[]
    nodes=depth=0
    while stack:
        a,b,s,t=stack.pop()
        if s==t:
            continue
        if s-t==1 and b-a<=EPS:
            out.append((a,b))
            depth=max(depth,a.denominator.bit_length(),b.denominator.bit_length())
            continue
        nodes+=1
        if nodes>CAP:
            return None,nodes-1,depth
        z=(a+b)/2
        v=variation(seq,z,homogeneous=True)
        assert s>=v>=t
        stack.extend(((z,b,v,t),(a,z,s,v)))
    # Re-evaluate all endpoints using independent Fraction Horner signs.
    assert len(out)==int_inf(seq,-1)-int_inf(seq,1)
    assert all(variation(seq,l)-variation(seq,u)==1 for l,u in out)
    assert all(p[1]<=q[0] for p,q in zip(out,out[1:]))
    return tuple(out),nodes,depth


def audit(path):
    b=path.read_bytes()
    assert hashlib.sha1(f"blob {len(b)}\0".encode()+b).hexdigest()==BLOB
    s=b.decode()
    q=s[s.index('std::cout << "Kameny 3'):s.index('} //namespace internal')]
    a=q.split('std::cout << "Kameny 4')
    z=a[1].split('std::cout << "Polynomial with large and small clustered roots')
    assert "NT(10),12" in a[0] and "assert(3 ==" in a[0]
    assert "NT(10),24" in z[0] and "assert( 4 ==" in z[0]
    assert "NT(10),20" in z[1] and "assert( 4 ==" in z[1]
    # Coefficients transcribed by reading operations, not by assuming comments
    # are exact (the Kameny 3 comment's c^2 is not the literal multiplier).
    c=10**12
    k=terms({0:-3,2:c})
    k3=plus(multiply(k,k),terms({9:c}))
    a=10**24
    k4=terms({0:4,4:-4*a,7:4,8:a*a,11:2*a,14:1})
    a=10**20
    k=( -1,a)
    k=multiply(k,k)
    cl=plus(terms({12:1}),tuple(-x for x in multiply(k,k)))
    rows=[]
    for label,p,gold in (("Kameny 3",k3,3),("Kameny 4",k4,4),("large/small cluster",cl,4)):
        seq=sturm(p)
        assert int_inf(seq,-1)-int_inf(seq,1)==gold
        row=dict(label=label,degree=len(p)-1,source_count=gold,exact_count=gold)
        for name,r in (("Cauchy",degree_bound(p)),("sparse_dyadic",sparse_radius(p))):
            t=time.process_time_ns()
            found,n,bits=trace(seq,p,r)
            row[name]=dict(verified=found is not None and len(found)==gold,splits=n,
                           max_bracket_denominator_bits=bits,radius=str(r),
                           cpu_ms=(time.process_time_ns()-t)/1e6)
        rows.append(row)
    return dict(git_blob=BLOB,source_ref=REF,verified_exact_counts=len(rows),results=rows,
                shared_split_cap=CAP,precision=str(EPS),fit_admitted=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,required=True)
    a=p.parse_args();assert a.threads==1
    a.out.write_text(json.dumps(audit(a.source),indent=2,sort_keys=True)+"\n")
