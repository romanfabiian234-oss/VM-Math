"""Hard compilation and ideal-real bounds for a verified Mix7 relative policy.
Only the canonical ordered pair conventions L (latest) and F (first) are
certified. Width two has a unique pair. No floating-point error guarantee.
"""
from fractions import Fraction as Q
from math import isfinite

def _real(x):
    if type(x)not in(int,float)or(type(x)is float and not isfinite(x)):
        raise ValueError('expected finite scalar')
    return Q(x)

def _upper(z):
    """Rational upper bound on exp(-z) via a positive Taylor partial sum."""
    if z<=0:raise ValueError('nonpositive margin')
    term=total=Q(1)
    for i in range(1,25):
        term*=z/i
        total+=term
    return 1/total

def error_bound(e_table,e_route,n):
    if type(n)is not int or n<0:raise ValueError('number of instructions')
    return n*e_table+n*(n+1)//2*e_route

def safe_length(e_table,e_route):
    if e_table<=0 or e_route<0:raise ValueError('need positive table and nonnegative route error')
    a,b=0,1
    while error_bound(e_table,e_route,b)*2<1:b*=2
    while a+1<b:
        k=(a+b)//2
        if error_bound(e_table,e_route,k)*2<1:a=k
        else:b=k
    return a

def certify(rows,coefficients,table,rules):
    """Accept only after matching every primitive and each endpoint rule.
    The table/rules are external reference values, not trusted learner data.
    """
    if len(rows)!=6 or len(coefficients)!=6 or len(table)!=6 or len(rules)!=6:
        raise ValueError('six operators expected')
    compiled=[];gaps=[];routes=[]
    for k,(group,ab,expected,rule)in enumerate(zip(rows,coefficients,table,rules,strict=True)):
        if len(group)!=49 or len(ab)!=2 or rule not in ('L','F')or len(expected)!=7 or any(len(r)!=7 for r in expected):
            raise ValueError('invalid operation specification')
        a,b=map(_real,ab);d=a if rule=='L'else-a
        if d<=max(0,b):raise ValueError('unverified rule')
        # (p,q) ranges over a finite triangle; sum a larger infinite
        # rectangle, with the target weight normalized to one.
        routes.append(1-(1-_upper(2*d))*(1-_upper(d-b)))
        for j,raw in enumerate(group):
            values=list(map(_real,raw));t=expected[j//7][j%7]
            if len(values)!=7 or type(t)is not int or not 0<=t<=6:raise ValueError('bad table')
            candidates=sorted(range(7),key=values.__getitem__,reverse=True)
            h,l=candidates[:2]
            if h!=t or values[h]<=values[l]:raise ValueError('unverified primitive')
            compiled.append(h);gaps.append(values[h]-values[l])
    tab=6*_upper(min(gaps));route=max(routes)
    return bytes(compiled)+bytes(int(t=='F')for t in rules),tab,route,safe_length(tab,route)

def execute(payload,word):
    if type(payload)is not bytes or len(payload)!=300 or max(payload[:294])>6 or max(payload[294:])>1:
        raise ValueError('invalid compiled payload')
    if type(word)not in(tuple,list)or not word:raise ValueError('word')
    s=[]
    for a in word:
        if type(a)is not int or not 0<=a<13:raise ValueError('input ID')
        if a<7:s.append(a);continue
        if len(s)<2:raise ValueError('underflow')
        if payload[294+a-7]:l,r=s[:2];del s[:2]
        else:l,r=s[-2:];del s[-2:]
        s.append(payload[(a-7)*49+7*l+r])
    if len(s)!=1:raise ValueError('unreduced')
    return s[0]
