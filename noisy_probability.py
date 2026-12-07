"""Exact Bayesian moments with an explicit noisy measurement likelihood."""
from bisect import bisect_left
from dataclasses import dataclass
from fractions import Fraction as Q

from affine_slice import rational
from conditional_moments import Moments


def additive_likelihood(report,errors):
    """P(report | hidden total) when report = total + independent error."""
    if type(report) is not int:
        raise ValueError('integer report required')
    if any(type(d) is not int for d in errors):
        raise ValueError('integer error offsets required')
    error={z:rational(p) for z,p in errors.items()}
    if any(p<0 for p in error.values()) or sum(error.values())!=1:
        raise ValueError('error law must be a distribution')
    return {report-off:p for off,p in error.items() if p}


def combine_independent(reports):
    """Only for distinct reports conditionally independent given the total."""
    matches=None
    for r in reports:
        if any(type(k) is not int for k in r):
            raise ValueError('integer hidden totals required')
        terms={k:rational(v) for k,v in r.items()}
        if any(not 0<=v<=1 for v in terms.values()):
            raise ValueError('invalid likelihood')
        if matches is None:
            matches=terms
        else:
            matches={k:v*terms[k] for k,v in matches.items() if k in terms and terms[k] and v}
    if matches is None:
        raise ValueError('at least one attested report required')
    return matches


@dataclass(frozen=True)
class Prior:
    status: str
    totals: frozenset
    denominator: int
    rows: tuple
    peak: int
    work: int


def validate_likelihood(likelihood):
    if any(type(k) is not int for k in likelihood):
        raise ValueError('integer hidden total required')
    probabilities={k:rational(v) for k,v in likelihood.items()}
    if any(not 0<=v<=1 for v in probabilities.values()):
        raise ValueError('likelihood outside probability range')
    return {k:v for k,v in probabilities.items() if v}


def prepare(events, totals, *, base=0, limit=4096, max_work=1_000_000, max_bits=8192):
    if type(base) is not int or any(type(x) is not int or x<1 for x in (limit,max_work,max_bits)):
        raise ValueError('integer base and positive limits required')
    counts=frozenset(totals)
    if any(type(x) is not int for x in counts):
        raise ValueError('integer hidden total required')
    sequence=[]
    fixed_total=0
    for a,b,raw in events:
        p=rational(raw)
        if type(a) is not int or type(b) is not int or not 0<=p<=1:
            raise ValueError('invalid event')
        if p==1:
            base+=b
            fixed_total+=a
        elif p:
            sequence.append((a,b,p.numerator,p.denominator))
    targets=sorted(k-fixed_total for k in counts)
    if not targets:
        return Prior('impossible',counts,1,(),0,0)
    lo=sum(min(0,a) for a,_,_,_ in sequence)
    hi=sum(max(0,a) for a,_,_,_ in sequence)
    def reachable(x):
        i=bisect_left(targets,x+lo)
        return i<len(targets) and targets[i]<=x+hi
    if not reachable(0):
        return Prior('impossible',counts,1,(),0,0)
    front={0:(1,base,base*base)}
    peak,work,den=1,0,1
    for a,b,u,v in sequence:
        lo-=min(0,a)
        hi-=max(0,a)
        den*=v
        if den.bit_length()>max_bits:
            return Prior('unresolved',counts,1,(),peak,work)
        new={}
        for s,(mass,m1,m2) in front.items():
            for da,db,p in ((0,0,v-u),(a,b,u)):
                work+=1
                if work>max_work:
                    return Prior('unresolved',counts,1,(),peak,work)
                if not reachable(s+da):
                    continue
                x,y,z=new.get(s+da,(0,0,0))
                r=(x+p*mass,y+p*(m1+db*mass),z+p*(m2+2*db*m1+db*db*mass))
                if any(abs(k).bit_length()>max_bits for k in r):
                    return Prior('unresolved',counts,1,(),peak,work)
                new[s+da]=r
                peak=max(peak,len(new))
                if len(new)>limit:
                    return Prior('unresolved',counts,1,(),peak,work)
        if not new:
            return Prior('impossible',counts,1,(),peak,work)
        front=new
    return Prior('ready',counts,den,tuple((hidden+fixed_total,v) for hidden,v in front.items()),peak,work)


def posterior(prior, likelihood):
    probabilities=validate_likelihood(likelihood)
    if not probabilities.keys()<=prior.totals:
        raise ValueError('measurement needs totals absent from prepared table')
    peak,work=prior.peak,prior.work
    if prior.status=='unresolved':
        return Moments('unresolved',None,None,None,peak,work)
    m=s=z=Q(0)
    for hidden,(a,b,c) in prior.rows:
        p=probabilities.get(hidden,0)
        m+=a*p
        s+=b*p
        z+=c*p
    if not m:
        return Moments('impossible',Q(0),None,None,peak,work)
    mean=s/m
    return Moments('exact',m/prior.denominator,mean,z/m-mean*mean,peak,work)


def inferred(events, likelihood, **bounds):
    probabilities=validate_likelihood(likelihood)
    return posterior(prepare(events,probabilities,**bounds),probabilities)
