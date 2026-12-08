"""Offline exact cuts and sign samples for one-x-per-side rational inequalities.

Every finite cut is p+q*sqrt(d), with rational strings (rational cut: q=d=0).
Open regions and cut points are evaluated in the original expressions, not
by trusting a cleared polynomial or omitting internal denominator holes.
"""
from fractions import Fraction as Q
from functools import cmp_to_key
from math import isqrt
import re

from vm_neural_mobius_oracle import form, parse, plus, subst, times
from vm_neural_radical_oracle import _substitute

REL = re.compile(r"<=|>=|<|>")
CHECK = {"<": lambda s:s<0, "<=": lambda s:s<=0,
         ">": lambda s:s>0, ">=": lambda s:s>=0}


def _sqrt(x):
    if x<0:return None
    a,b=isqrt(x.numerator),isqrt(x.denominator)
    return Q(a,b) if a*a==x.numerator and b*b==x.denominator else None


def _q(x):
    if type(x) not in (int,str,Q) or len(str(x))>1500:
        raise ValueError("cut component is not a bounded exact rational")
    return Q(x)


def _cut(x):
    """Normalize common exact cut encodings without factoring radicands."""
    if isinstance(x,dict):
        if "value" in x and "p" not in x:return _cut(x["value"])
        p,q,d=(_q(x[k]) for k in ("p","q","d"))
    elif isinstance(x,(tuple,list)) and len(x)==3:p,q,d=map(_q,x)
    else:return _q(x),Q(0),Q(0)
    if d<0:raise ValueError("negative radicand")
    root=_sqrt(d)
    if q==0:return p,Q(0),Q(0)
    if root is not None:return p+q*root,Q(0),Q(0)
    return p,q,d


def _equal(a,b):
    p,q,d=a;r,s,e=b
    return p==r and ((q==s==0) or ((q>0)==(s>0) and q*q*d==s*s*e))


def equal_cut(a,b):
    """Exact cut identity, allowing rational or rescaled radical aliases."""
    try:return _equal(_cut(a),_cut(b))
    except (ValueError,TypeError,ArithmeticError,KeyError):return False


def _interval(z,bits):
    p,q,d=z
    if q==0:return p,p
    s=1<<bits
    n=isqrt((d.numerator*s*s)//d.denominator)
    a,b=p+q*Q(n,s),p+q*Q(n+1,s)
    return min(a,b),max(a,b)


def _narrower():
    # The grammar itself is bounded; cap precision to keep oracle costs finite.
    return (16,32,64,128,256,512,1024,2048,4096,8192)


def _compare(a,b):
    if _equal(a,b):return 0
    for w in _narrower():
        am,ap=_interval(a,w);bm,bp=_interval(b,w)
        if ap<=bm:return -1
        if bp<=am:return 1
    raise ValueError("cut separation exhausted")


def _between(a,b):
    if a is None:
        hi=_interval(b,16)[0];return Q(hi.numerator//hi.denominator-1)
    if b is None:
        lo=_interval(a,16)[1];return Q(lo.numerator//lo.denominator+1)
    for w in _narrower():
        ar=_interval(a,w)[1];bl=_interval(b,w)[0]
        if ar<bl:return (ar+bl)/2
    raise ValueError("interior sampling exhausted")


def _sign(x):
    return (x>0)-(x<0)


def _pair_sign(p,q,d):
    if not p:return _sign(q)
    if not q or _sign(p)==_sign(q):return _sign(p)
    cmp=_sign(p*p-q*q*d)
    return cmp*_sign(p)


def _rational_cut(x):
    return x,Q(0),Q(0)


def _format(x):
    return dict(zip(("p","q","d"),map(str,x),strict=True))


def classify_inequality(text):
    """Return exact ordered cuts and truth for every open interval and point."""
    r=dict(status="refused",reason=None,cuts=[],open_truth=[],cut_truth=[],
           cut_kinds=[],samples=[],degree=None,coefficients=None,operator=None)
    if not isinstance(text,str) or not text.isascii() or len(text)>661:
        return dict(r,reason="inequality_bound")
    ops=list(REL.finditer(text))
    if len(ops)!=1 or "=" in text[:ops[0].start()]+text[ops[0].end():]:
        return dict(r,reason="malformed_comparison")
    op=ops[0];r["operator"]=op[0]
    try:
        trees,count=parse(text[:op.start()]+"="+text[op.end():])
    except ValueError as e:
        return dict(r,reason="malformed",syntax_reason=str(e))
    if max(count)>1:return dict(r,reason="multiple_occurrences_on_one_side")
    holes=set()
    try:
        (a,b),(c,d)=(form(t,holes) for t in trees)
    except ZeroDivisionError:
        return dict(r,reason="identically_zero_denominator",domain_empty=True)
    except ValueError as e:
        return dict(r,reason="unsupported_grammar",scope_reason=str(e))
    poly=plus(times(a,d),times(c,b),-1)
    deg=len(poly)-1;r.update(degree=deg,coefficients=list(map(str,poly)))
    roots=[]
    if deg==1:
        roots=[_rational_cut(-poly[0]/poly[1])]
    elif deg==2:
        C,B,A=poly;D=B*B-4*A*C
        r["discriminant"]=str(D)
        if D>=0:
            center=-B/(2*A);scale=abs(1/(2*A));s=_sqrt(D)
            if s is not None:
                roots=[_rational_cut(z) for z in {center-scale*s,center+scale*s}]
            else:roots=[(center,-scale,D),(center,scale,D)]
    elif deg!=0:return dict(r,reason="degree_out_of_scope")
    tags=[]
    for cut,kind in [(x,"root") for x in roots]+[(_rational_cut(x),"hole") for x in holes]:
        know=next((k for z,k in tags if _equal(cut,z)),None)
        if know is None:tags.append((cut,{kind}))
        else:know.add(kind)
    try:
        tags.sort(key=cmp_to_key(lambda x,y:_compare(x[0],y[0])))
        borders=[None]+[p for p,_ in tags]+[None]
        samples=[Q(0)] if not tags else [_between(x,y) for x,y in zip(borders,borders[1:])]
        lhs,rhs=trees; pred=CHECK[op[0]]
        each=[pred(_sign(subst(lhs,x)-subst(rhs,x))) for x in samples]
        points=[]
        for (p,q,d),kind in tags:
            if q:
                a,b=_substitute(lhs,(p,q),d);c,e=_substitute(rhs,(p,q),d)
                points.append(pred(_pair_sign(a-c,b-e,d)))
            else:
                try:points.append(pred(_sign(subst(lhs,p)-subst(rhs,p))))
                except ZeroDivisionError:points.append(False)
            if "hole" in kind and points[-1]:
                raise ValueError("hole erroneously admitted")
    except (ValueError,ArithmeticError) as e:
        return dict(r,reason="unverified_partition",detail=str(e))
    return dict(r,status="solved",cuts=[_format(x) for x,_ in tags],open_truth=each,cut_truth=points,
                cut_kinds=["+".join(sorted(t)) for _,t in tags],samples=list(map(str,samples)))


def verify_inequality(text,proposed):
    """Verify exact partition sets, preserving point exclusions and order."""
    gold=classify_inequality(text)
    try:
        if proposed["status"]!=gold["status"]:raise ValueError("wrong result status")
        if gold["status"]!="solved":
            if proposed.get("reason")!=gold["reason"]:raise ValueError("wrong refusal reason")
            if any(proposed.get(k) for k in ("cuts","open_truth","cut_truth")):
                raise ValueError("refusal carries a partition")
        else:
            cuts=proposed["cuts"]
            if len(cuts)!=len(gold["cuts"]) or not all(equal_cut(a,b) for a,b in zip(cuts,gold["cuts"],strict=True)):
                raise ValueError("wrong or unsorted exact cuts")
            for k in ("open_truth","cut_truth"):
                actual=list(proposed[k])
                if not all(type(x) is bool for x in actual) or actual!=gold[k]:
                    raise ValueError("wrong exact truth at "+k)
        return dict(ok=True,reason=None,classification=gold)
    except (ValueError,TypeError,KeyError) as e:
        return dict(ok=False,reason=str(e),classification=gold)
