"""Exact pairwise co-legality on distinct, strictly positive integer inputs.

Rows (a,b,c,k) encode a*x0+b*x1+c*x2 >= k. Start from necessary conditions
only. If one positive integer divides another *distinct* positive one then
the latter is at least twice the former. A product dividing a third value
implies this individually for each factor. In sum/difference divisibility,
the nonzero absolute dividend is at least as large as the absolute divisor.
Distinct inputs ensure no zero difference. A variable dividing a product
is deliberately NOT weakened to division of a factor: we discard it in
the linear relaxation. Every infeasibility proof uses a nonnegative integer
combination equaling 0 >= k for k>0 for each of the six strict orders.
No corpus, parameters or question labels are consulted.
"""
from itertools import combinations_with_replacement,permutations
from collections import Counter
from pathlib import Path
from hashlib import sha256
from math import gcd
from functools import reduce
import json,argparse
import d12xar_colegal_grid as C
E=C.E
def unit(i):return tuple(int(j==i)for j in range(3))
def combine(a,b,m=1,n=1):return tuple(m*x+n*y for x,y in zip(a,b,strict=True))
def e(mask):
    if mask not in (1,2,4):raise ValueError('expected physical variable')
    return unit(mask.bit_length()-1)
def required(d,order):
    if d[0]=='all_integers':return []
    if d[0]=='and':return [r for sub in d[1]for r in required(sub,order)]
    assert d[0] in ('nonzero_monomial_divides_polynomial','nonzero_polynomial_divides_polynomial')
    _,bottom,top=d
    if type(bottom)is int:bottom=((bottom,1),)
    def lin(poly):
        if len(poly)==1:
            assert abs(poly[0][1])==1
            return e(poly[0][0])
        (a,k),(b,l)=poly
        assert k==1 and abs(l)==1
        u,v=e(a),e(b)
        if l==-1 and order.index(u.index(1))<order.index(v.index(1)):u,v=v,u
        return combine(u,v,1,l)
    if len(top)==1 and top[0][0].bit_count()>1:
        # z | x*y. No individual factor restriction follows.
        assert len(bottom)==1 and bottom[0][0]in (1,2,4)
        return []
    if len(bottom)==1 and len(top)==1:
        # x | y, or x*z | y. Distinctness makes y >= 2*x.
        divisor=bottom[0][0];u=lin(top)
        assert 1<=divisor.bit_count()<=2 and not divisor&top[0][0]
        return [combine(u,unit(j),1,-2)+(0,)for j in range(3)if (divisor>>j)&1]
    return [combine(lin(top),lin(bottom),1,-1)+(0,)]
def rows(domains,i,j,order):
    low,mid,high=map(unit,order)
    return [low+(1,),combine(mid,low,1,-1)+(1,),combine(high,mid,1,-1)+(1,)]+required(domains[i],order)+required(domains[j],order)
def reduce_line(v):
    g=reduce(gcd,v)
    return tuple(k//g for k in v)if g else v
def eliminate(system):
    m=len(system)
    raw=[a+tuple(int(i==j)for j in range(m))for i,a in enumerate(system)]
    for k in range(3):
        pos=[v for v in raw if v[k]>0];neg=[v for v in raw if v[k]<0]
        raw=[v for v in raw if v[k]==0]+[reduce_line(combine(a,b,-b[k],a[k]))for a in pos for b in neg]
        for v in raw:
            if not any(v[:3])and v[3]>0:return v[4:]
    return None
def valid(system,multipliers):
    if type(multipliers)not in (tuple,list)or len(system)!=len(multipliers):return False
    if not all(type(v)is int and v>=0 for v in multipliers):return False
    aggregate=tuple(sum(n*row[j]for n,row in zip(multipliers,system))for j in range(4))
    return aggregate[:3]==(0,0,0)and aggregate[3]>0

def classify():
    domains,programs=C.catalogue()
    found,left=C.grid(20)
    bad={};unresolved=[]
    for i,j in left:
        proof=[]
        for order in permutations(range(3)):
            sys=rows(domains,i,j,order)
            cert=eliminate(sys)
            if cert is None:break
            assert valid(sys,cert);proof.append(cert)
        if len(proof)<6:unresolved.append((i,j))
        else:bad[i,j]=tuple(proof)
    for (i,j),x in found.items():
        assert len(set(x))==3 and min(x)>0
        assert all(C.Q.value(programs[k],x)is not None for k in (i,j))
    assert set(found)|set(bad)|set(unresolved)==set(combinations_with_replacement(range(len(domains)),2))
    return domains,found,bad,unresolved
def run():
    domains,found,bad,unknown=classify()
    # Every feasible member of the finite grid must satisfy the relaxation.
    check=0
    for x in permutations(range(1,11),3):
        order=tuple(sorted(range(3),key=x.__getitem__))
        for i,d in enumerate(domains):
            if not E.defined(d,x):continue
            for row in rows(domains,i,i,order):
                assert sum(a*v for a,v in zip(row[:3],x,strict=True))>=row[3]
                check+=1
    cert=[(list(k),v)for k,v in sorted(bad.items())]
    witnesses=[(list(k),v)for k,v in sorted(found.items())]
    return dict(route='colegal_dual_certificates',source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
        domains=len(domains),common=len(found),disjoint=len(bad),unknown=unknown,
        orders=len(bad)*6,sanity_inequalities=check,max_witness=max(max(x)for x in found.values()),
        witnesses=witnesses,dual=cert,
        limits='Exactly three distinct positive integer values, signed exact intermediates/output. Strict vertex positivity is not a language claim. Positive input upper bounds of at least the largest witness preserve this dichotomy. Unknown means unknown, never an infeasibility label.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,required=True)
    a=p.parse_args();d=run()
    with a.out.open('x')as f:json.dump(d,f,sort_keys=True,indent=2)
