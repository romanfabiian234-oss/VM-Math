"""Exact centered interval certificate for source atan approximation identities."""
import argparse,hashlib,json,re
from collections import Counter
from fractions import Fraction as Q
from functools import lru_cache
from pathlib import Path
import audit_flyspeck_elementary_box_v336 as v

BLOB="8b9660effa430a1e5d631b42504ec70fabd8ac8e"
v.FUN.add("atn")

def raw_atan(x):
    if abs(x)>Q(1,2):raise v.Outside("small arctangent required")
    a=sum(((-1)**i*x**(2*i+1)/(2*i+1) for i in range(26)),Q(0))
    b=a+x**53/53
    return min(a,b),max(a,b)

@lru_cache(maxsize=1536)
def atan(x):
    if abs(x)>1:raise v.Outside("atan domain")
    if x<0:
        a,b=atan(-x); return -b,-a
    if x<=Q(1,2):return raw_atan(x)
    # Both angles are nonnegative and their sum is < pi/2:
    # atan(x) = atan(1/2)+atan((x-1/2)/(1+x/2)).
    a,b=raw_atan(Q(1,2));c,d=raw_atan((x-Q(1,2))/(1+x/2))
    return a+c,b+d

def ran(e,x):
    if isinstance(e,Q):return e,e
    if isinstance(e,str):
        if e!="x":raise v.Outside("free term")
        return x
    k,a,*z=e; l,h=ran(a,x)
    if k=="atn":return atan(l)[0],atan(h)[1]
    if k=="pow":return v.power((l,h),z[0])
    if k=="--":return -h,-l
    if k=="abs":return (Q(0) if l<=0<=h else min(abs(l),abs(h))),max(abs(l),abs(h))
    q,r=ran(z[0],x)
    if k=="+":return l+q,h+r
    if k=="-":return l-r,h-q
    if k=="*":return v.mul((l,h),(q,r))
    if k=="/":return v.mul((l,h),v.reciprocal((q,r)))
    raise v.Outside("unsupported")

def binop(k,a,b):
    if isinstance(a,Q) and isinstance(b,Q):
        if k=="+":return a+b
        if k=="-":return a-b
        if k=="*":return a*b
        if k=="/" and b:return a/b
    if k in ("+","-") and b==0:return a
    if k=="+" and a==0:return b
    if k=="*" and (a==0 or b==0):return Q(0)
    if k=="*" and a==1:return b
    if k in ("*","/") and b==1:return a
    return k,a,b

def diff(e):
    op=binop
    if isinstance(e,Q):return Q(0)
    if e=="x":return Q(1)
    k,a,*r=e
    d=diff(a)
    if k=="atn":return op("/",d,op("+",Q(1),("pow",a,2)))
    if k=="--":return op("*",Q(-1),d)
    if k=="pow":
        n=r[0]
        return Q(0) if not n else op("*",op("*",Q(n),("pow",a,n-1)),d)
    if k=="abs":raise v.Outside("non-differentiable")
    b=r[0];z=diff(b)
    if k in ("+","-"):return op(k,d,z)
    if k=="*":return op("+",op("*",d,b),op("*",a,z))
    if k=="/":return op("/",op("-",op("*",d,b),op("*",a,z)),("pow",b,2))
    raise v.Outside("unsupported derivative")

def gap(goal):
    a,b,strict=goal
    if isinstance(a,tuple) and a[0]=="abs":
        return [binop("-",b,a[1]),binop("+",b,a[1])],strict
    return [binop("-",b,a)],strict

def prove(expr,box,strict,mode,limit):
    def low(d):
        plain=ran(expr,d)[0]
        if mode=="direct":return plain
        m=sum(d)/2;unit=(m,m)
        slope=ran(grad,d)
        delta=(d[0]-m,d[1]-m)
        return max(plain,ran(expr,unit)[0]+v.mul(slope,delta)[0])
    grad=diff(expr) if mode=="centered" else None
    todo=[(0,0,box)];cert={};steps=0
    while todo and steps<limit:
        j,k,d=todo.pop();steps+=1
        a=low(d)
        if a>0 or (a==0 and not strict):
            cert[j,k]=(d,a);continue
        if j>=18:return False,steps
        m=sum(d)/2;todo.extend([(j+1,2*k+1,(m,d[1])),(j+1,2*k,(d[0],m))])
    if todo:return False,steps
    def replay(j,k,d):
        if (j,k) in cert:
            a=low(d)
            assert (d,a)==cert[j,k] and (a>0 or (a==0 and not strict))
            return 1
        m=sum(d)/2
        return replay(j+1,2*k,(d[0],m))+replay(j+1,2*k+1,(m,d[1]))
    assert replay(0,0,box)==len(cert)
    return True,steps

def test():
    assert atan(Q(0))==(0,0) and Q(78,100)<atan(Q(1))[0]<atan(Q(1))[1]<Q(79,100)
    assert ran(diff(("atn","x")),(Q(0),Q(1)))==(Q(1,2),Q(1))
    x,b=v.spec(r"&0 <= x /\ x <= &1 ==> abs (atn x - x) < &1")
    g,s=gap(x);assert all(prove(y,b["x"],s,"centered",63)[0] for y in g)
    return 3

def audit(path):
    raw=path.read_bytes()
    sha=hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()
    if sha!=BLOB:raise ValueError("source mismatch")
    text=raw.decode();t={"source_blocks_before_named_attribution":Counter(),"credited_approximation_and_derivatives":Counter()}
    cuts=text.split("(* A polynomial approximation of atn *)")
    for pos,segment in enumerate(cuts):
        z=re.sub(r"\(\*.*?\*\)","",segment,flags=re.S)
        count=t[list(t)[pos]]
        for expr in re.findall(r"\blet\s+ineq(?:1|2|_abs)\s*=\s*`([^`]+)`",z):
            count["stated_targets"]+=1
            g,box=v.spec(expr); gs,s=gap(g)
            if set(box)!={"x"}:raise ValueError("domain")
            for mode in ("direct","centered"):
                rz=[prove(x,box["x"],s,mode,255) for x in gs]
                count[mode+"_fully_verified"]+=all(k for k,n in rz)
                count[mode+"_work"]+=sum(n for k,n in rz)
    return dict(git_blob=sha,counts=t,self_checks=test(),fit_admitted=False)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--threads",type=int,required=True)
    a=p.parse_args();assert a.threads==1;test()
    a.out.write_text(json.dumps(audit(a.source),indent=2,sort_keys=True)+"\n")
