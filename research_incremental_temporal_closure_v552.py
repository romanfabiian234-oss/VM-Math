"""Incrementally refine exact strict temporal closure; refuse inconsistent edits."""
import argparse
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from random import Random
from experiment_queue import atomic
from research_strict_temporal_inference_v551 import strict_closure,witness

def plus(a,b):
    return a[0]+b[0],a[1] or b[1]
def insert(A,edge):
    u,v,w,s=edge;z=(w,s);back=A[v][u]
    if back is not None and plus(back,z)>(0,False):
        return None
    # All paths newly improved contain the inserted arc once: a nonpositive
    # circuit can be discarded, including a zero non-strict circuit.
    N=len(A);B=[row[:] for row in A]
    lands=[(j,a) for j,a in enumerate(A[v]) if a is not None]
    for i,old in enumerate(A):
        if old[u] is None:continue
        x=plus(old[u],z);row=B[i]
        for j,b in lands:
            q=plus(x,b)
            if row[j] is None or q>row[j]:row[j]=q
    return B

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    g=Random(552);C=Counter()
    for _ in range(270):
        n=g.randint(3,18);E=[];A=strict_closure(n,E)
        for k in range(24):
            x=g.randrange(n);y=g.randrange(n)
            if k%4==0 and A[y][x] is not None:
                q,b=A[y][x];q=-q
                edge=(x,y,q,k%8==0)
            else:
                edge=(x,y,F(g.randint(-17,22),g.randint(1,7)),g.choice((True,False)))
            B=insert(A,edge);full=strict_closure(n,[*E,edge])
            assert B==full
            C['edits']+=1
            if B is None:
                C['rejected_inconsistent']+=1
                assert A==strict_closure(n,E)
            else:
                C['redundant']+=B==A
                E.append(edge);A=B
            if k%6==0:
                assert (witness(n,[*E] if B is not None else [*E,edge]) is None)==(B is None)
                C['independent_witness_crosschecks']+=1
    atomic(a.out,dict(route='incremental_exact_strict_closure',controls=C,
      contract='From a consistent exact closure, reject a single inserted edge iff an old return path makes a positive or strict zero circuit; otherwise update each pair using any old prefix and suffix through that edge. The result is independent of speculative sibling edits. Removing or loosening an existing edge requires rollback to an earlier closure or full recomputation.'))
if __name__=='__main__':main()
