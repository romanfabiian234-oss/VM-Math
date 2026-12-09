"""Exact rational interval certificates for inert small HOL inequalities."""
from collections import Counter
from fractions import Fraction as Q
from functools import lru_cache
from itertools import product
from math import factorial
from pathlib import Path
import argparse, hashlib, json, re

BLOB="0ebc6cf2a5c11ded839bc3eca3dc46e7cd365258"
FUN={"sin","cos","exp","log","abs"}
TOKEN=re.compile(r"\s+|--|[&#][0-9]+(?:\.[0-9]+)?|[0-9]+|[A-Za-z][A-Za-z0-9_]*|[()+*/-]")
class Outside(ValueError):pass
def lex(s):
    out=[]; at=0
    for m in TOKEN.finditer(s):
        if m.start()!=at:raise Outside("unsupported syntax")
        at=m.end()
        if not m[0].isspace():out.append(m[0])
    if at!=len(s):raise Outside("unsupported syntax")
    return out
def syntax(s):
    q=lex(s);i=0
    def get():
        nonlocal i
        if i==len(q):raise Outside("incomplete term")
        x=q[i];i+=1;return x
    def prefix():
        x=get()
        if x=="(":
            val=expr()
            if get()!=")":raise Outside("unbalanced term")
            return val
        if x in FUN or x=="--":return (x,prefix())
        if x.startswith(("&","#")):return Q(x[1:])
        if re.fullmatch("[a-z][a-z0-9_]*",x):return x
        raise Outside("unsupported term")
    def expr(n=0):
        nonlocal i
        left=prefix()
        while i<len(q):
            t=q[i];p={"+":16,"-":18,"*":20,"/":22,"pow":24}.get(t,0)
            if p<=n:break
            i+=1
            if t=="pow":
                x=get()
                if not x.isdigit() or int(x)>12:raise Outside("exponent cap")
                left=t,left,int(x)
            else:left=t,left,expr(p-int(t in ("+","*")))
        return left
    v=expr()
    if i!=len(q):raise Outside("trailing input")
    return v
def mul(x,y):
    c=[a*b for a,b in product(x,y)];return min(c),max(c)
def reciprocal(x):
    if x[0]<=0<=x[1]:raise Outside("possible pole")
    return 1/x[1],1/x[0]
def power(x,n):
    if n%2:return x[0]**n,x[1]**n
    if n==0:return Q(1),Q(1)
    a,b=sorted([i**n for i in x])
    return (Q(0) if x[0]<=0<=x[1] else a),b

@lru_cache(maxsize=2048)
def exp0(x):
    if abs(x)>16:raise Outside("exp radius")
    if x<0:return reciprocal(exp0(-x))
    t=s=Q(1);n=42
    for k in range(1,n+1):t=t*x/k;s+=t
    # Positive series tail dominated by geometric ratios <= x/(n+2).
    tail=t*x/(n+1)/(1-x/(n+2))
    return s,s+tail
def atanh_log(x):
    y=(x-1)/(x+1)
    if not 0<=y<=Q(1,3):raise Outside("log reduction")
    n=30
    low=2*sum((y**(2*i+1)/Q(2*i+1) for i in range(n)),Q(0))
    return low,low+2*y**(2*n+1)/Q(2*n+1)/(1-y*y)
LOG2=atanh_log(Q(2))
@lru_cache(maxsize=2048)
def log0(x):
    if not Q(1,65536)<=x<=65536:raise Outside("log domain")
    n=0
    while x<1:x*=2;n-=1
    while x>2:x/=2;n+=1
    a,b=atanh_log(x);c,d=sorted((n*LOG2[0],n*LOG2[1]))
    return a+c,b+d
@lru_cache(maxsize=2048)
def trig0(fun,x):
    if abs(x)>16:raise Outside("trig radius")
    n=56
    s=sum(((-1)**(k//2)*x**k/factorial(k) for k in range(int(fun=="sin"),n+1,2)),Q(0))
    e=abs(x)**(n+1)/factorial(n+1) # Lagrange, derivatives globally bounded by 1.
    return s-e,s+e

def interval(e,box):
    if isinstance(e,Q):return e,e
    if isinstance(e,str):
        if e not in box:raise Outside("unbound")
        return box[e]
    op,x,*rest=e
    a,b=interval(x,box)
    if op=="--":return -b,-a
    if op=="pow":return power((a,b),rest[0])
    if op=="abs":
        return (Q(0) if a<=0<=b else min(abs(a),abs(b))),max(abs(a),abs(b))
    if op in ("log","exp"):
        f=log0 if op=="log" else exp0
        return f(a)[0],f(b)[1]
    if op in ("sin","cos"):
        lo,hi=trig0(op,(a+b)/2);d=(b-a)/2
        return max(Q(-1),lo-d),min(Q(1),hi+d)
    c,d=interval(rest[0],box)
    if op=="+":return a+c,b+d
    if op=="-":return a-d,b-c
    if op=="*":return mul((a,b),(c,d))
    if op=="/":return mul((a,b),reciprocal((c,d)))
    raise Outside("unknown operator")

def cmp(s):
    p=0;at=[]
    for i,c in enumerate(s):
        if c=="(":p+=1
        elif c==")":p-=1
        elif p==0 and c in "<>" and (i==0 or s[i-1] not in "<>"):at.append(i)
    if len(at)!=1:raise Outside("not one comparison")
    j=at[0];n=2 if s[j+1:j+2]=="=" else 1
    x,y=syntax(s[:j]),syntax(s[j+n:])
    if s[j]==">":x,y=y,x
    return x,y,n==1
def strip(s):
    s=s.strip()
    while s.startswith("(") and s.endswith(")"):
        p=0; end=0
        for i,c in enumerate(s):
            if c=="(":p+=1
            if c==")":p-=1
            if p==0:end=i;break
        if end!=len(s)-1:break
        s=s[1:-1].strip()
    return s
def spec(s):
    if s.count("==>")!=1:raise Outside("not one implication")
    a,b=s.split("==>");lo={};hi={}
    for f in a.split("/\\"):
        x,y,_=cmp(strip(f))
        if isinstance(x,str) and not isinstance(y,str):
            c,d=interval(y,{})
            if c!=d:raise Outside("inexact endpoint")
            hi[x]=min(c,hi.get(x,c))
        elif isinstance(y,str) and not isinstance(x,str):
            c,d=interval(x,{})
            if c!=d:raise Outside("inexact endpoint")
            lo[y]=max(c,lo.get(y,c))
        else:raise Outside("not an axis box")
    if not lo or set(lo)!=set(hi) or any(lo[k]>=hi[k] for k in lo):raise Outside("incomplete box")
    return cmp(strip(b)),{k:(lo[k],hi[k]) for k in lo}
def certify(goal,box,cap):
    x,y,strict=goal
    def margin(d):
        a=interval(x,d)[1];b=interval(y,d)[0]
        return b-a
    def split(d,k):
        a,b=d[k];m=(a+b)/2
        return ({**d,k:(a,m)},{**d,k:(m,b)})
    q=[(box,())];proof={};seen=0
    while q and seen<cap:
        b,path=q.pop();seen+=1
        try:m=margin(b)
        except Outside:m=None
        if m is not None and (m>0 or (not strict and m==0)):proof[path]=m;continue
        if len(path)==14:return False,seen
        # Balanced exploration relative to each original axis width.
        k=max(sorted(box),key=lambda u:(b[u][1]-b[u][0])/(box[u][1]-box[u][0]))
        q.extend((v,path+((k,i),)) for i,v in reversed(list(enumerate(split(b,k)))))
    if q:return False,seen
    def verify(p,b):
        if p in proof:
            x=margin(b);assert x==proof[p] and (x>0 or (not strict and x==0))
            return 1
        axes={g[len(p)][0] for g in proof if len(g)>len(p) and g[:len(p)]==p}
        assert len(axes)==1
        k=next(iter(axes));return sum(verify(p+((k,i),),v) for i,v in enumerate(split(b,k)))
    assert verify((),box)==len(proof)
    return True,seen

def test():
    assert syntax("-- x pow 2")==("pow",("--","x"),2)
    assert exp0(Q(0))==(1,1) and exp0(Q(1))[0]>Q(27,10) and exp0(Q(1))[1]<Q(28,10)
    assert Q(69,100)<LOG2[0]<LOG2[1]<Q(70,100) and log0(Q(1))==(0,0)
    assert trig0("sin",Q(0))==(0,0) and trig0("cos",Q(0))==(1,1)
    assert certify(*spec(r"&0 <= x /\ x <= &1 ==> exp x < &3"),1)==(True,1)
    assert not certify(*spec(r"&0 <= x /\ x <= &1 ==> &1 / x < &3"),31)[0]
    return 6

def audit(path):
    raw=path.read_bytes()
    sha=hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()
    if sha!=BLOB:raise ValueError("source mismatch")
    s=raw.decode();sections=re.split(r"\(\* MetiTarski home page \*\)",s)
    counts={}
    for idx,z in enumerate(sections):
        z=re.sub(r"\(\*.*?\*\)","",z,flags=re.S);t=Counter()
        for body in re.findall(r"\bverify_ineq\s+default_params\s+5\s+`([^`]+)`",z):
            t["source_calls"]+=1
            try:parsed=spec(body)
            except Outside as e:t[str(e)]+=1;continue
            t["parsed"]+=1
            base,n=certify(*parsed,1)
            ok,n=certify(*parsed,63)
            t["root_certified"]+=base;t["partition_certified"]+=ok;t["cells"]+=n
        counts["attributed_or_unresolved_origin_diagnostics" if idx else "pre_attribution_site_examples"]=t
    return dict(git_blob=sha,source_sha256=hashlib.sha256(raw).hexdigest(),counts=counts,self_checks=test(),fit_admitted=False)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--threads",type=int,required=True)
    a=p.parse_args();assert a.threads==1
    test();a.out.write_text(json.dumps(audit(a.source),indent=2,sort_keys=True)+"\n")
