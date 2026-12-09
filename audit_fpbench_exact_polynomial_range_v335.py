"""Ideal real polynomial ranges only; does not model floating point or run FPCore."""
import argparse,collections,hashlib,itertools,json,math,re
from pathlib import Path
from fractions import Fraction as F
from audit_smt_rdl_v325 import forms,Reject
from audit_flyspeck_bernstein_hol_syntax_v333 import bernstein,interval,product,plus

SOURCES=dict([["apron.fpcore","d38996006867dfa306c4b95495a0511689e1bfaa"],["daisy.fpcore","5bd54bc41f40b4d8f6cbe4c0b8c102acda092178"],["fptaylor-extra.fpcore","b6dfe80489c0f3d2df8c3a3b5443aa407e8adcf3"],["fptaylor-real2float.fpcore","28c6a29ae4007fe9125dbf9f5afbb1a9b15daab9"],["fptaylor-tests.fpcore","c03af2e2126c201f2489934427fa5bf4ba7c52e4"],["hamming-ch3.fpcore","6d9636cc2f61423e3ce48e558e76a0e20f325f7a"],["rosa.fpcore","9893921f560174d6184ab8fc7c7e810fe08e789f"],["rump.fpcore","626048aa4e4f466a26b206ae111d8c4240ebff00"],["salsa.fpcore","43dcab5c9aef19f707ba85055df0f422c4a9b347"]])
NUM=re.compile(r"[-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][-+]?\d{1,2})?(?:/[1-9][0-9]*)?\Z")
def number(x):
    if not isinstance(x,str) or len(x)>48 or not NUM.fullmatch(x):raise Reject("not_exact_number")
    try:return F(x)
    except (ValueError,ZeroDivisionError):raise Reject("not_exact_number")

def poly(e,v):
    n=len(v);zero=(0,)*n
    if isinstance(e,str):
        if e in v:return {tuple(int(x==e) for x in v):F(1)}
        return {zero:number(e)}
    if not e or e[0] not in ("+","-","*","/","pow"):
        raise Reject("unsupported_real_expression")
    op,*args=e
    if not args:raise Reject("bad_expression")
    if op=="pow":
        if len(args)!=2 or not isinstance(args[1],str) or args[1] not in tuple(map(str,range(9))):
            raise Reject("unsupported_power")
        a=poly(args[0],v);out={zero:F(1)}
        for _ in range(int(args[1])):out=product(out,a)
        return out
    x=[poly(a,v) for a in args]
    out=x[0]
    if op=="-" and len(x)==1:return plus({},out,F(-1))
    for q in x[1:]:
        if op=="+":out=plus(out,q)
        elif op=="-":out=plus(out,q,F(-1))
        elif op=="*":out=product(out,q)
        elif set(q)=={zero} and q[zero]:out=plus({},out,1/q[zero])
        else:raise Reject("nonconstant_division")
        if len(out)>256 or any(sum(e)>10 for e in out):raise Reject("polynomial_cap")
    if op=="/" and len(x)!=2:raise Reject("division_arity")
    return out

def direct(e,w):
    if isinstance(e,str):return w[e] if e in w else number(e)
    op,*args=e;x=[direct(a,w) for a in args]
    if op=="+":return sum(x,F(0))
    if op=="-":return x[0]-sum(x[1:],F(0)) if len(x)>1 else -x[0]
    if op=="*":return math.prod(x)
    if op=="/":return x[0]/x[1]
    if op=="pow":return x[0]**int(x[1])
    raise AssertionError("unsupported direct expression")

def extract(f):
    if not isinstance(f,list) or not f or f[0]!="FPCore":raise Reject("unsupported_record")
    g=f[1:]
    if g and isinstance(g[0],str):g=g[1:]
    if len(g)<2 or not isinstance(g[0],list):raise Reject("missing_arguments")
    v=tuple(g[0]);meta=g[1:-1];body=g[-1]
    if not v or len(v)>7 or not all(isinstance(x,str) for x in v) or len(set(v))!=len(v):raise Reject("variable_cap")
    if len(meta)%2 or not all(isinstance(k,str) and k.startswith(":") for k in meta[::2]) or len(set(meta[::2]))!=len(meta[::2]):
        raise Reject("metadata")
    p=dict(zip(meta[::2],meta[1::2]))
    if p.get(":fpbench-domain") in ("controls","robotics") or p.get(":pre") is None:raise Reject("domain_unspecified_or_excluded")
    lo={};hi={};todo=[p[":pre"]]
    while todo:
        a=todo.pop()
        if isinstance(a,list) and a and a[0]=="and" and len(a)>1:
            todo.extend(a[1:]);continue
        if not isinstance(a,list) or not a or a[0] not in ("<","<=",">",">=") or len(a) not in (3,4):
            raise Reject("not_axis_box")
        seq=a[1:] if a[0] in ("<","<=") else a[:0:-1]
        for x,y in zip(seq,seq[1:]):
            if isinstance(x,str) and x in v:
                z=number(y);hi[x]=min(z,hi.get(x,z))
            elif isinstance(y,str) and y in v:
                z=number(x);lo[y]=max(z,lo.get(y,z))
            else:raise Reject("not_axis_box")
    if set(lo)!=set(v) or set(hi)!=set(v) or any(lo[x]>=hi[x] for x in v):raise Reject("not_full_box")
    return v,body,tuple((lo[x],hi[x]) for x in v)

def probe(f):
    var,body,box=extract(f)
    p=poly(body,var)
    if not p:raise Reject("constant_zero")
    deg=tuple(max(m[i] for m in p) for i in range(len(box)))
    if math.prod(x+1 for x in deg)>1200:raise Reject("tensor_cap")
    coeff=bernstein(p,box,deg);a,b=min(coeff.values()),max(coeff.values())
    c,d=interval(p,box)
    for point in itertools.product(*[tuple(dict.fromkeys((x,(x+y)/2,y))) if i==0 else (x,y) for i,(x,y) in enumerate(box)]):
        result=direct(body,dict(zip(var,point)))
        assert a<=result<=b and c<=result<=d
    hit=(d-c)>0 and (b-a)*5<=(d-c)*4
    return (tuple(sorted(p.items())),box),hit,(b-a)<(d-c),max(deg)

def audit(root):
    seen=set();counts=collections.Counter();by={}
    for f,sha in SOURCES.items():
        data=(root/f).read_bytes()
        if hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()!=sha:
            raise ValueError("identity mismatch")
        c=collections.Counter();by[f]=c
        for x in forms(data.decode()):
            c["records"]+=1
            try:k,hit,better,degree=probe(x)
            except Reject as e:c[str(e)]+=1;continue
            if k in seen:c["duplicate_exact_polynomial_box"]+=1;continue
            seen.add(k)
            c["bounded"]+=1;c["strictly_tighter"]+=better;c["width_improvement_ge20_percent"]+=hit
            c["genuinely_nonlinear"]+=any(sum(m)>1 for m,w in k[0])
        counts.update(c)
    return {"source_commit":"408c85c030990e6bf08b7b9f5abeb6b23ac452e7","counts":counts,
        "files":by,"fit_admitted":False,
        "next_gate":counts["width_improvement_ge20_percent"]>=20 and sum(c["width_improvement_ge20_percent"]>0 for c in by.values())>=3}

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--source",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    a.add_argument("--threads",type=int,required=True)
    p=a.parse_args();assert p.threads==1
    e=forms("(FPCore (x) :pre (< 0 x 1) (pow (- x 0.5) 2))")[0]
    assert probe(e)[2]
    p.out.write_text(json.dumps(audit(p.source),indent=2,sort_keys=True)+"\n")
