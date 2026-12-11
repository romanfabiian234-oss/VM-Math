"""Sharp same-class probability bounds with uniform marginals but unknown joint law."""
import argparse
from fractions import Fraction
from functools import cache
from itertools import chain
from pathlib import Path
from experiment_queue import atomic


def laws(counts):
    n=sum(counts)
    if n<2 or any(k<=0 for k in counts):
        raise ValueError("need at least two items and positive represented classes")
    s=counts.count(1)
    lo=Fraction(max(0,2*max(counts)-n),n)
    hi=1-Fraction(2 if s==1 else s,n)
    iid=sum(Fraction(k,n)**2 for k in counts)
    srs=Fraction(sum(k*(k-1) for k in counts),n*(n-1))
    return lo,hi,srs,iid


def certificates(counts):
    n=sum(counts)
    labels=list(chain.from_iterable([i]*c for i,c in enumerate(counts)))
    shift=[(i+n//2)%n for i in range(n)]
    single=[]
    cycles=[]
    cursor=0
    for c in counts:
        members=list(range(cursor,cursor+c))
        cursor+=c
        if c==1:
            single+=members
        else:
            cycles.append(members)
    if len(single)==1:
        cycles[0]+=single
    elif single:
        cycles.append(single)
    top=[-1]*n
    for cycle in cycles:
        for i,j in zip(cycle,cycle[1:]+cycle[:1]):
            top[i]=j
    return labels,shift,top


def exact_assignment(labels):
    n=len(labels)
    @cache
    def visit(mask):
        i=mask.bit_count()
        if i==n:
            return 0,0
        options=[]
        for j in range(n):
            if j!=i and not (mask>>j)&1:
                v=visit(mask|(1<<j))
                if v is not None:
                    m=int(labels[i]==labels[j])
                    options.append((v[0]+m,v[1]+m))
        if options:
            return min(x for x,_ in options),max(y for _,y in options)
    return tuple(Fraction(x,n) for x in visit(0))


def partitions(n,minimum=1):
    if n==0:
        yield ()
    for k in range(minimum,n+1):
        for tail in partitions(n-k,k):
            yield (k,)+tail


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--threads',type=int)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    closed=ambiguous=uniform_vs_iid=large=0
    for n in range(2,16):
        for counts in partitions(n):
            lo,hi,srs,iid=laws(counts)
            labels,*witnesses=certificates(counts)
            assert lo<=srs<=hi
            for perm,pair in zip(witnesses,(lo,hi)):
                assert list(range(n))==sorted(perm)
                assert not any(i==j for i,j in enumerate(perm))
                assert Fraction(sum(labels[i]==labels[j] for i,j in enumerate(perm)),n)==pair
            ambiguous+=lo!=hi
            uniform_vs_iid+=srs!=iid
            if n<=10:
                assert (lo,hi)==exact_assignment(labels)
                closed+=1
            else:
                large+=1
    example=laws((2,2))
    assert example==(0,1,Fraction(1,3),Fraction(1,2))
    atomic(a.out,dict(route='coupling_law_not_identified_by_marginals',
        independent_assignment_checked=closed,additional_witness_checked=large,
        marginal_law_ambiguous=ambiguous,srs_differs_iid=uniform_vs_iid,
        same_input_example=[str(x) for x in example]))


if __name__=='__main__':
    main()
