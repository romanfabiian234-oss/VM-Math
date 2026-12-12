"""Exact numeric-origin census for validated, nonempty binary marker streams.

Inputs are supplied positive/zero integer physical coordinates and the
observed steps (left value, opcode, right value, output). These are arithmetic
constraints only. No prose, intent, hidden constants or answer inference.
"""
from collections import Counter
from functools import lru_cache
from itertools import chain, islice

def op(a,k,b):
    if k==0:return a+b
    if k==1:return a-b
    if k==2:return a*b
    if k==3:return a//b if b and not a%b else None
    raise ValueError("operator")

def choices(x,steps):
    if type(x)!=tuple or not 3<=len(x)<=6 or any(type(q)!=int or not 0<=q<=999999 for q in x):
        raise ValueError("physical coordinates")
    if type(steps)!=tuple or not 1<=len(steps)<=6:raise ValueError("steps")
    refs=list(x);opts=[]
    for row in steps:
        if type(row)!=tuple or len(row)!=4 or any(type(v)!=int or not 0<=v<2**128 for v in row):
            raise ValueError("typed row")
        a,k,b,y=row
        if op(a,k,b)!=y:raise ValueError("inexact marker")
        for v in (a,b):
            opts.append(tuple(i for i,u in enumerate(refs) if u==v))
        refs.append(y)
    return tuple(opts)

class Attachments:
    """All assignments, with globally connected register ancestry.

    The position l=2*j+side refers to step j. IDs 0..n-1 are original
    physical slots, n+j is the output of step j. Each position is distinct.
    """
    def __init__(self,x,steps,*,once=False):
        if type(once)!=bool:raise ValueError("usage contract")
        self.x=x;self.steps=steps;self.once=once
        self.options=options=choices(x,steps)
        n=len(x)
        self.ops=tuple(k for _,k,_,_ in steps)
        # A strict topological chain in which every earlier node has
        # positive outdegree ends in the sole possible sink, the last node.
        need=((1<<(len(steps)-1))-1)<<n
        forced=[set() for _ in options]
        @lru_cache(None)
        def count(t,mask):
            if t==len(options):return int(mask&need==need)
            total=0
            for src in options[t]:
                bit=1<<src
                if once and mask&bit:continue
                rest=count(t+1,mask|bit)
                if rest:
                    # This state is reached from the initial prefix and
                    # has a feasible suffix; the link belongs to some graph.
                    forced[t].add(src)
                    total+=rest
            return total
        self.count=count(0,0)
        self.possible=tuple(tuple(sorted(v)) for v in forced)
        self.states=count.cache_info().currsize
        self._count=count

    def assignments(self):
        def walk(mask,seq):
            t=len(seq)
            if t==len(self.options):yield seq;return
            for i in self.options[t]:
                if self.once and mask&(1<<i):continue
                nxt=mask|(1<<i)
                if self._count(t+1,nxt):yield from walk(nxt,seq+(i,))
        if self.count:yield from walk(0,())

    def facts(self):
        """No projected certainty from an empty feasible set."""
        if not self.count:return {}
        n=len(self.x);opts=self.possible
        fixed=[i for i,v in enumerate(opts) if len(v)==1]
        pairs=[j for j in range(len(self.steps)) if 2*j in fixed and 2*j+1 in fixed]
        phys=[j for j in pairs if opts[2*j]!=opts[2*j+1] and
              max(opts[2*j][0],opts[2*j+1][0])<n]
        facts=dict(occurrences=len(opts),forced_links=len(fixed),
             forced_physical=sum(opts[t][0]<n for t in fixed),
             forced_register=sum(opts[t][0]>=n for t in fixed),
             forced_from_multiple=sum(len(self.options[t])>1 for t in fixed),
             ordered_pairs=len(pairs),distinct_physical_pairs=len(phys),
             total_operations=len(self.steps))
        for label in ('forced_links','ordered_pairs','forced_from_multiple','distinct_physical_pairs'):
            facts['any_'+label]=int(bool(facts[label]))
        for key,match in (('physical',lambda i:i<n),('register',lambda i:i>=n)):
            projections=[{i if match(i)else None for i in row} for row in opts]
            present=any(any(i is not None for i in s)for s in projections)
            facts[key+'_map_fixed_nonempty']=int(present and all(len(s)==1 for s in projections))
            facts[key+'_map_varies']=int(any(len(s)>1 for s in projections))
            facts[key+'_map_absent']=int(not present)
        return facts

def execute(x,ops,seq):
    vals=list(x);clean=min(x)>0
    for i,k in enumerate(ops):
        y=op(vals[seq[2*i]],k,vals[seq[2*i+1]])
        if y is None:return None,False
        vals.append(y)
        clean &= y>=0
    return vals[-1],clean

def signature(n,ops,seq):
    # Each earlier register is live. Identical expanded terms retain all
    # exact divisions; duplicating a shared term repeats the same test.
    if 3 in ops:
        vals=[(-1,j) for j in range(n)]
        for i,k in enumerate(ops):
            a,b=(vals[j] for j in seq[2*i:2*i+2])
            if k in (0,2)and a>b:a,b=b,a
            vals.append((k,a,b))
        return vals[-1]
    vals=[{(j,):1} for j in range(n)]
    for i,k in enumerate(ops):
        a,b=(vals[j] for j in seq[2*i:2*i+2])
        p=Counter()
        if k==2:
            for ma,ca in a.items():
                for mb,cb in b.items():p[tuple(sorted(ma+mb))]+=ca*cb
        else:
            p.update(a)
            for m,c in b.items():p[m]+=c if k==0 else -c
        vals.append({m:c for m,c in p.items() if c})
    return tuple(sorted(vals[-1].items()))

def worlds(x):
    n=len(x)
    starts=(x,(1,)*n,(2,)*n,(6,)*n,tuple(range(1,n+1)),tuple(range(n,0,-1)),(12,)*n)
    for start in starts:
        yield start
        for i,a in enumerate(start):
            for v in (a+1,a-1,a*2,1,2,3,4,6,12):
                if 1<=v<=999999 and v!=a:yield start[:i]+(v,)+start[i+1:]
    for start in starts+((0,)*n,(-1,)*n,(-6,)*n):
        for i in range(n):
            for v in (0,-1,-2,1,2,3,6):
                yield start[:i]+(v,)+start[i+1:]

def classify(s):
    """Certify exact signed partial behavior; an unsuccessful search is unknown."""
    if not s.count:return {'terminal':'no_graph'}
    x=s.x;n=len(x);ops=s.ops
    seen={};touched=0
    for seq in islice(s.assignments(),4096):
        assert execute(x,ops,seq)[0]==s.steps[-1][-1]
        seen.setdefault(signature(n,ops,seq),seq)
        touched+=1
    assert touched==min(4096,s.count)
    out=dict(enumerated=touched,keys=len(seen),all_seen=touched==s.count)
    if len(seen)==1:
        return dict(out,terminal='unknown' if touched<s.count else
          'one_graph' if s.count==1 else 'same_term' if 3 in ops else 'same_polynomial')
    ref,*rest=seen.values();budget=65536
    first=None
    for w in dict.fromkeys(worlds(x)):
        a,ok=execute(w,ops,ref)
        for seq in rest:
            if budget==0:break
            budget-=1
            b,valid=execute(w,ops,seq)
            if a==b:continue
            kind='value_nonnegative' if ok and valid else 'definedness' if None in (a,b) else 'value_signed'
            hit=dict(out,terminal=kind,witness=(w,ref,seq,a,b))
            if kind=='value_nonnegative':return hit
            if first is None:first=hit
        if not budget:break
    return first or dict(out,terminal='unknown')

