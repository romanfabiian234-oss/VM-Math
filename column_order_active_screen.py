"""Prefilter candidate order disagreements for training only; no held labels."""
import argparse
from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import process_time

from audit_learned_scaled_gauss import packed
from column_order_model import orders
from pivot_risk_experiment import admitted
from train_value_support_verifier import atom


def plausible(A,order,w=30):
    """Off-line exact staged-width preview; must be reproduced by actual learned ALU."""
    z=[[*[a[i] for i in order],a[-1]] for a in A];n=len(z);rank=0
    def fits(q):return max(abs(q.numerator).bit_length(),q.denominator.bit_length())<=w
    for col in range(n):
        choices=[r for r in range(rank,n) if z[r][col]]
        if not choices:continue
        p=next((r for r in choices if abs(z[r][col])==1),choices[0])
        z[rank],z[p]=z[p],z[rank]
        u=z[rank][col]
        z[rank]=[x/u for x in z[rank]]
        if any(not fits(x) for x in z[rank]):return False
        for i in range(n):
            if i==rank or not z[i][col]:continue
            a=z[i][col];new=[]
            for x,y in zip(z[i],z[rank],strict=True):
                tmp=a*y
                if not fits(tmp):return False
                q=x-tmp
                if not fits(q):return False
                new.append(q)
            z[i]=new
        rank+=1
    return True


def matrices():
    for label in ("active_banded","active_hub","active_scaled"):
        for n in (4,5,6):
            for i in range(48):
                name=f"active-col-v1/{label}/{n}/{i}"
                r=Random(int.from_bytes(sha256(name.encode()).digest(),"big"))
                A=[]
                for j in range(n):
                    a=[]
                    for k in range(n):
                        q=Q(0)
                        if label=="active_banded" and (abs(j-k)<=1 or r.randrange(8)==0):
                            q=Q(r.choice((-6,-3,1,3,7)),r.choice((5,7,11,13,17,23,31)))
                        if label=="active_hub" and (k in (0,n-1) or r.randrange(4)==0):
                            q=Q(r.choice((-5,-3,2,4,5)),r.choice((7,11,13,17,29,37)))
                        if label=="active_scaled" and r.randrange(5):
                            q=Q(r.choice((-7,-3,2,5,7)),r.choice((2,3,5,7)))
                        if k==j:q+=Q(r.choice((2,3,4)),r.choice((5,7,11)))
                        a.append(q)
                    A.append(a)
                if label!="active_banded":
                    v=A[0].copy()
                    for j in range(1,n):
                        coeff=Q((2**r.randrange(2,9)+r.randrange(1,11))*r.choice((-1,1)),r.choice((3,5,13)))
                        A[j]=[x+coeff*y for x,y in zip(A[j],v)]
                if label=="active_scaled":
                    for j in range(0,n,2):
                        factor=Q(r.randrange(19,199),r.choice((3,11,19,23)))
                        A[j]=[k*factor for k in A[j]]
                x=[Q(r.choice((-3,-2,-1,1,2,3))) for _ in range(n)]
                rows=[tuple(_+[sum(a*b for a,b in zip(_,x,strict=True))]) for _ in A]
                r.shuffle(rows)
                yield name,label,tuple(rows)


def evaluate():
    c=process_time();stats=Counter();kept=Counter();output=[]
    for i,f,A in matrices():
        key=(f,len(A));stats["generated"]+=1
        if kept[key]>=3:continue
        if not admitted(A,24):stats["literal_outside"]+=1;continue
        x=packed(A,24);O=orders(*x)
        if len(O)<2:stats["same_candidates"]+=1;continue
        choices={k:plausible(A,q) for k,q in O.items()};stats["checked"]+=1
        if set(choices.values())!={False,True}:continue
        if choices.get("as_given",False) and choices.get("min_degree",choices.get("as_given",False)):continue
        kept[key]+=1
        output.append(dict(id=i,family=f,matrix=[[str(x) for x in row] for row in A],preview=choices))
    return dict(n=len(output),counts=stats,
                selections={f"{f}/{n}":k for (f,n),k in sorted(kept.items())},
                original_for_learning_only=output,cpu_seconds=process_time()-c)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--threads",type=int,default=1)
    p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    q=evaluate();atom(a.out,q);print(json.dumps({k:v for k,v in q.items() if k!="original_for_learning_only"}))
