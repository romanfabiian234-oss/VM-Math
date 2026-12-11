"""Reduce exact tangency proof to a quadratic range when structure actually matches."""
import argparse
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from statistics import median
from time import process_time_ns
from experiment_queue import atomic
from research_exact_polynomial_modulus_v569 import trim,evalp
from research_exact_lipschitz_boundary_v570 import classify
from research_hybrid_lipschitz_gate_v571 import adaptive,power_mult,cases

def reduce_square(c):
    c=trim(c);d=len(c)-1
    if d<2 or d>4 or d%2:return None
    k=d//2;s=c[-1];y=[F(0)]*k+[F(1)]
    target=[q/s for q in c]
    for j in range(k-1,-1,-1):
        val=power_mult(y,y)[k+j]
        y[j]=(target[k+j]-val)/2
    exact=power_mult(y,y)
    if any(s*exact[i]!=c[i] for i in range(1,d+1)):return None
    return s,tuple(y),c[0]-s*exact[0]
def quadratic_range(c,a,b):
    lo=min(evalp(c,a),evalp(c,b));hi=max(evalp(c,a),evalp(c,b))
    if len(c)>2:
        p=-c[1]/(2*c[2])
        if a<p<b:lo=min(lo,evalp(c,p));hi=max(hi,evalp(c,p))
    return lo,hi
def decision(d,a,b,K):
    d=trim(d);c=[-x for x in d];c[0]+=K
    g=c if c[-1]!=0 else trim(c);q=list(d);q[0]+=K
    if len(c)==1:return adaptive(d,a,b,K)
    # If either side satisfies the exact squared-offset identity, so does its
    # sign-reversed counterpart shifted by 2K. Both are checked independently.
    X,Y=reduce_square(c),reduce_square(q)
    if X is None or Y is None:return adaptive(d,a,b,K)
    mins=[]
    for S,P,t in [X,Y]:
        l,h=quadratic_range(P,a,b)
        v=F(0) if l<=0<=h else min(l*l,h*h)
        w=max(l*l,h*h)
        m=S*(v if S>0 else w)+t
        mins.append(m)
    weak=min(mins)>=0
    return dict(weak_lipschitz=weak,strict_derivative=min(mins)>0,strict_secant=weak),'square_offset_proof'

def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    panels={};T={}
    for j,(kind,d,l,h,k) in enumerate(cases()):
        ref=classify(d,l,h,k)
        rs={};pairs=[('first_gate',adaptive),('structured',decision)]
        if j%2:pairs.reverse()
        for name,f in pairs:
            u=process_time_ns();z,way=f(d,l,h,k);spent=(process_time_ns()-u)/1e6
            assert z==ref
            T.setdefault(kind,{}).setdefault(name,[]).append(spent)
            rs[name]=way
        c=panels.setdefault(kind,Counter())
        c['checks']+=1;c['structure_certificates']+=rs['structured']=='square_offset_proof'
    atomic(a.out,dict(route='structured_lipschitz_tangency_gate',panels=panels,
      cpu_median_ms={k:{a:round(median(v),6) for a,v in d.items()}for k,d in T.items()},
      scope='Candidate structural proof only when expanding the entire polynomial exactly confirms a signed quadratic square plus rational offset on both sides. Otherwise use the earlier adaptive gate with fallback. Same generated V571 roots: engineering timing, not new generality evidence.'))
if __name__=='__main__':main()
