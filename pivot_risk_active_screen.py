"""Training-only exact preview for finding first-pivot outcome disagreements.

This module proposes original matrices for expensive learned ALU verification.
It is not used by any runtime pivot policy and never screens a test matrix.
"""
import argparse
from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import process_time


def fits(v,width=24):
    return max(abs(v.numerator).bit_length(),v.denominator.bit_length())<=width


def preview(source,first):
    a=[list(r) for r in source];n=len(a);rank=0
    for c in range(n):
        eligible=[i for i in range(rank,n) if a[i][c]]
        if not eligible:
            if c==0:raise ValueError("screen expects eligible first column")
            continue
        j=first if c==0 else next((i for i in eligible if abs(a[i][c])==1),eligible[0])
        if j not in eligible:raise ValueError("forced training preview pivot ineligible")
        a[j],a[rank]=a[rank],a[j];x=a[rank][c]
        a[rank]=[s/x for s in a[rank]]
        if not all(map(fits,a[rank])):return False
        for i in range(n):
            if i==rank or not a[i][c]:continue
            factor=a[i][c];u=[]
            for y,z in zip(a[i],a[rank]):
                v=factor*z
                if not fits(v):return False
                w=y-v
                if not fits(w):return False
                u.append(w)
            a[i]=u
        rank+=1
    return True


def sources():
    # Training-only synthetic recipes, deliberately distinct from the
    # existing two held cohorts and outside author probes.
    for fam in ("rational_border","scaled_blocks","rare_shared_factor"):
        for n in (4,5,6):
            for j in range(45):
                name=f"active-screen-v1/{fam}/{n}/{j}"
                r=Random(int.from_bytes(sha256(name.encode()).digest(),"big"))
                a=[[Q(r.choice((-3,-2,-1,0,1,2,3))) if k<=i+1 else Q(0)
                    for k in range(n)] for i in range(n)]
                for k in range(n):a[k][k]+=7
                x=[Q(r.randrange(-3,5),r.choice((1,1,2))) for _ in range(n)]
                if fam=="rational_border":
                    u=a[0][:]
                    for i in range(1,n):
                        coeff=Q(r.choice((-1,1))*(2**r.randrange(7,14)+r.randint(1,21)),r.choice((3,5,7,13)))
                        a[i]=[t+coeff*h for t,h in zip(a[i],u)]
                elif fam=="scaled_blocks":
                    for i in range(n):
                        coeff=Q((2**r.randrange(8,16)+r.randint(1,101))*(-1 if i%2 else 1),r.choice((1,3,5,7,11)))
                        a[i]=[t*coeff for t in a[i]]
                else:
                    primes=(17,19,23,29,31,37,41,43,47,53,59,61)
                    rr=r.sample(primes,n);cc=r.sample(primes,n)
                    x=[t*cc[i] for i,t in enumerate(x)]
                    a=[[t/Q(rr[i]*cc[k]) for k,t in enumerate(y)] for i,y in enumerate(a)]
                    u=a[0][:]
                    for i in range(1,n):
                        h=Q(r.choice((-3,-2,-1,1,2,3)))
                        a[i]=[t+h*q for t,q in zip(a[i],u)]
                z=[tuple(v+[sum(p*q for p,q in zip(v,x))]) for v in a]
                r.shuffle(z)
                yield name,fam,tuple(z)


def evaluate():
    c=process_time();seen=Counter();counts=Counter();output=[]
    for i,f,q in sources():
        shape=(f,len(q));key=f+"/dim"+str(len(q));seen[key]+=1
        if counts[shape]>=3:continue
        if not all(fits(v) for r in q for v in r):continue
        eligible=[j for j,r in enumerate(q) if r[0]]
        if not 2<=len(eligible)<=6:continue
        height=lambda j: sum((abs(q[j][0].numerator).bit_length(),q[j][0].denominator.bit_length()))
        unit=next((j for j in eligible if abs(q[j][0])==1),eligible[0])
        cheap=min(eligible,key=lambda j:(height(j),abs(q[j][0])!=1,j))
        y={j:preview(q,j) for j in eligible}
        if set(y.values())!={False,True}:continue
        # At least one of the two established controls must have a
        # potentially rescuable outcome. This is training-data enrichment.
        if y[unit] and y[cheap]:continue
        counts[shape]+=1
        output.append(dict(id=i,family=f,matrix=[[str(t) for t in z] for z in q],
            bounded_train_preview=y,unit_first=unit,height=cheap))
    return dict(n=len(output),scanned=dict(seen),admitted_for_training_only=output,cpu_seconds=process_time()-c)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True);p.add_argument("--threads",type=int,default=1)
    a=p.parse_args();z=evaluate();a.out.parent.mkdir(parents=True,exist_ok=True)
    t=a.out.with_suffix(".tmp");t.write_text(json.dumps(z,indent=2)+"\n");t.replace(a.out)
    print(json.dumps(dict(n=z["n"],scanned=z["scanned"],cpu_seconds=z["cpu_seconds"])))
