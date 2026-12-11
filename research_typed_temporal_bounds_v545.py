"""Exact projection of explicit typed temporal constraints."""
from collections import Counter
from fractions import Fraction as F
import argparse
from pathlib import Path
from random import Random
from experiment_queue import atomic

# CMU §10.7 example 10-5 Tables 10-10,10-11; Table 10-11 is definitive
# for indexed typed arcs, not the incomplete list of IDs in Table 10-10.
D0=(0,2,5,4,3,5,6,2,4,5,0)
R0=((0,1,'FS',0),(0,2,'FS',0),(0,4,'FS',0),(1,3,'SS',1),(1,4,'SF',1),
 (1,6,'FS',2),(2,5,'SS',2),(2,5,'FF',2),(3,6,'FS',0),(4,7,'SS',2),
 (4,8,'FS',0),(5,7,'FS',1),(5,8,'SS',3),(6,9,'FF',4),(7,9,'FS',0),
 (8,10,'FS',0),(9,10,'FS',0))
L0={3:2,6:6}; U0={0:0,5:16,6:16,9:16}
DISPLAYED_LOW=(0,0,0,0,0,2,6,8,5,11,16)
WORKED_LOW=(0,0,0,2,0,2,6,8,5,11,16)
DISPLAYED_HIGH=(0,0,1,2,6,3,6,9,12,11,16)
def validate(D,R,L,U,deadline,point):
    return all(x>=L.get(i,0) and x+D[i]<=U.get(i,deadline) and x+D[i]<=deadline for i,x in enumerate(point)) and all(
      point[b]+(D[b] if typ[1]=='F' else 0)>=point[a]+(D[a] if typ[0]=='F' else 0)+lag for a,b,typ,lag in R)

def fweight(D,r):
    i,j,t,k=r
    return i,j,k+(D[i] if t[0]=='F' else 0)-(D[j] if t[1]=='F' else 0)
def reduced(D,R,L,U,H):
    n=len(D);E=list(fweight(D,r) for r in R)
    for i,d in enumerate(D):
        E.extend(((n,i,L.get(i,0)),(i,n,d-min(U.get(i,H),H))))
    return E

def closure(n,E):
    A=[[None]*n for _ in range(n)]
    for i in range(n):A[i][i]=0
    for i,j,w in E:
        v=A[i][j]
        A[i][j]=w if v is None else max(v,w)
    for k in range(n):
        for i in range(n):
            if A[i][k] is None:continue
            for j in range(n):
                if A[k][j] is None:continue
                w=A[i][k]+A[k][j]
                if A[i][j] is None or A[i][j]<w:A[i][j]=w
        if any(A[i][i]>0 for i in range(n)):return None
    return A

def original_endpoints(D,R,L,U,H):
    # Separate independent graph: no weight substitution of task durations.
    n=len(D);O=2*n
    a=[]
    for i,d in enumerate(D):
        a += [(2*i,2*i+1,d),(2*i+1,2*i,-d),(O,2*i,L.get(i,0)),(2*i+1,O,-min(U.get(i,H),H))]
    for i,j,t,k in R:
        a.append((2*i+int(t[0]=='F'),2*j+int(t[1]=='F'),k))
    return a

def paths_from(src,n,E):
    x=[None]*n;x[src]=0
    for b in range(n):
        y=x.copy()
        for i,j,w in E:
            if x[i] is not None and (y[j] is None or y[j]<x[i]+w):y[j]=x[i]+w
        if x==y:return x
        x=y
    raise ValueError('positive circuit')
def compare(D,R,L,U,H):
    n=len(D);A=closure(n+1,reduced(D,R,L,U,H));E=original_endpoints(D,R,L,U,H)
    O=2*n
    try:
        check=[paths_from(s,O+1,E) for s in [O,*range(0,O,2)]]
    except ValueError:
        assert A is None
        return None
    assert A is not None
    ids=[O,*range(0,O,2)]; slots=[n,*range(n)]
    for row,i in zip(check,slots):assert [A[i][j] for j in slots]==[row[j] for j in ids]
    lo=[A[n][i] for i in range(n)];hi=[-A[i][n] for i in range(n)]
    assert validate(D,R,L,U,H,lo) and validate(D,R,L,U,H,hi)
    return lo,hi,A
def fmt(q):
    return str(q) if isinstance(q,F) else q
def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    X=compare(D0,R0,L0,U0,16)
    assert X is not None and compare(D0,R0,L0,U0,15) is None
    assert not validate(D0,R0,L0,U0,16,DISPLAYED_LOW)
    assert tuple(X[0])==WORKED_LOW
    assert validate(D0,R0,L0,U0,16,DISPLAYED_HIGH)
    assert {i for i in range(len(D0)) if X[1][i]!=DISPLAYED_HIGH[i]}=={1,4}
    for i in (1,4):
        assert X[1][i]==DISPLAYED_HIGH[i]+1
    controls=Counter(); rand=Random(544)
    for g in range(620):
        n=rand.randrange(2,8);D=[F(rand.randint(1,28),4) for i in range(n)]
        R=[(i,j,rand.choice(('FS','SS','FF','SF')),F(rand.randint(-10,12),4)) for i in range(n)
           for j in range(n) if i!=j and rand.random()<.23]
        L={i:F(rand.randint(0,16),4) for i in range(n) if rand.randrange(3)==0}
        U={i:F(rand.randint(9,65),4) for i in range(n) if rand.randrange(3)==0}
        H=F(rand.randint(18,78),4)
        W=compare(D,R,L,U,H)
        controls['infeasible' if W is None else 'feasible']+=1
        if W is None:continue
        A=W[-1]
        for i in range(n):
            j=(i+1)%n
            # Tightening to the exact extreme must admit a witness; 1/8 beyond impossible.
            lag=A[i][j]
            hit=compare(D,R+[(j,i,'SS',-lag)],L,U,H)
            miss=compare(D,R+[(j,i,'SS',-lag+F(1,8))],L,U,H)
            assert hit is not None and miss is None
            controls['attained_and_invalid_difference_checks']+=1
    atomic(a.out,dict(route='typed_temporal_bounds',
     cmu=dict(minimum_deadline=16,printed_earliest_mismatches=[i for i in range(len(D0)) if X[0][i]!=DISPLAYED_LOW[i]],
              worked_earliest_matches=True,printed_latest_feasible=True,latest_start_ceilings={i:[DISPLAYED_HIGH[i],X[1][i]] for i in (1,4)},tight_start_activities=[i for i in range(len(D0)) if X[0][i]==X[1][i]]),
     checks=controls,assumptions='Fixed duration per activity; typed relations are minimum endpoint differences, with exact rational constants; no worker-cap constraints. Feasibility is absence of a positive-weight cycle after anchoring releases and deadlines.'))
if __name__=='__main__':main()
