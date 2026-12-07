"""Joint origin probabilities for independent optional swaps."""
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction as Q

from affine_slice import rational


@dataclass(frozen=True)
class Distribution:
    status:str
    masses:dict
    peak:int
    transitions:int


def distribution(size,actions,query,*,limit=8192,bit_cap=8192,work_cap=1_000_000):
    if (type(size) is not int or not 1<=size<=128 or not 1<=len(query)<=3
        or len(set(query))!=len(query) or any(type(i) is not int or not 0<=i<size for i in query)
        or any(type(x) is not int or x<1 for x in (limit,bit_cap,work_cap))):
        raise ValueError('valid bounded state and distinct queried slots required')
    moves=[]
    for a,b,w in actions:
        p=rational(w)
        if any(type(x) is not int or not 0<=x<size for x in (a,b)) or a==b or not 0<=p<=1:
            raise ValueError('invalid swap')
        if p:
            moves.append((a,b,p.numerator,p.denominator))
    totals={tuple(query):1}
    denom,peak,work=1,1,0
    for a,b,u,v in reversed(moves):
        advanced=defaultdict(int)
        denom*=v
        if denom.bit_length()>bit_cap:
            return Distribution('unresolved',{},peak,work)
        for slots,m in totals.items():
            new=tuple(b if i==a else a if i==b else i for i in slots)
            if new==slots:
                advanced[slots]+=v*m
                work+=1
            elif u==v:
                advanced[new]+=u*m
                work+=1
            else:
                advanced[slots]+=(v-u)*m
                advanced[new]+=u*m
                work+=2
            peak=max(peak,len(advanced))
            if peak>limit or work>work_cap:
                return Distribution('unresolved',{},peak,work)
        totals=advanced
    return Distribution('exact',{k:Q(v,denom) for k,v in totals.items()},peak,work)


def conditional(result, index, origin):
    if result.status!='exact':
        return result.status,None,{}
    if not result.masses or type(index) is not int or not 0<=index<len(next(iter(result.masses))):
        raise ValueError('unknown evidence coordinate')
    selected={k:p for k,p in result.masses.items() if k[index]==origin}
    mass=sum(selected.values(),Q(0))
    if not mass:
        return 'impossible',mass,{}
    return 'exact',mass,{k:p/mass for k,p in selected.items()}
