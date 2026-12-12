"""Finite positive paired witnesses for ordered four-leaf arithmetic programs.

A tree is an int leaf or an (operator,left,right) tuple. Symbols are
+,-,*,/ in that order. Division is exact, child order is literal. A witness
is a pair of worlds agreeing on every input slot except one; every input
and intermediate must be a strictly positive integer.
"""
from itertools import permutations,product
from functools import lru_cache

OPS='+-*/'
CAP=16

def apply(a,o,b):
    if a is None or b is None:return None
    if o=='+':return a+b
    if o=='-':return a-b
    if o=='*':return a*b
    if o=='/':return a//b if b and a%b==0 else None
    raise ValueError('operator')

def eval_tree(t,x):
    if type(t)is int:return x[t]
    o,l,r=t
    v=apply(eval_tree(l,x),o,eval_tree(r,x))
    return v if v is not None and v>0 else None

def trees(lo,hi):
    if lo+1==hi:
        yield lo;return
    for m in range(lo+1,hi):
        for o,l,r in product(OPS,trees(lo,m),trees(m,hi)):
            yield o,l,r

def slots(t):
    if type(t)is int:return (t,)
    return slots(t[1])+slots(t[2])

@lru_cache(None)
def fixed(t):
    if type(t)is int:return {i:(i,)for i in range(1,CAP+1)}
    o,l,r=t;out={}
    for a,x in fixed(l).items():
        for b,y in fixed(r).items():
            v=apply(a,o,b)
            if v is not None and 1<=v<=CAP:out.setdefault(v,x+y)
    return out

@lru_cache(None)
def paired(t,i):
    # Retain one witness per attainable PAIR of outcomes. The unchanged
    # subtree is disjoint, so the same assignment works in both worlds.
    if type(t)is int:
        if t!=i:raise ValueError('wrong coordinate')
        return {(a,b):((a,),(b,))for a in range(1,CAP+1)for b in range(a+1,CAP+1)}
    o,l,r=t;out={};left=i in slots(l)
    for (a,b),(x,y)in paired(l if left else r,i).items():
        for c,z in fixed(r if left else l).items():
            p,q=(apply(a,o,c),apply(b,o,c))if left else(apply(c,o,a),apply(c,o,b))
            if p is None or q is None or p==q or not 1<=min(p,q)<=max(p,q)<=CAP:continue
            out.setdefault((p,q),(x+z,y+z)if left else(z+x,z+y))
    return out

def witness(t,i):
    # Transport a canonical pre-order input list to this slot permutation.
    ix=slots(t)
    if sorted(ix)!=[0,1,2,3]or i not in ix:raise ValueError('exactly four distinct slots')
    def perm(u):
        if type(u)is int:return ix.index(u)
        return u[0],perm(u[1]),perm(u[2])
    def restore(x):return tuple(x[ix.index(j)]for j in range(4))
    pairs=paired(perm(t),ix.index(i))
    if not pairs:raise ArithmeticError('undecided at this search cap')
    x,y=next(iter(pairs.values()));x=restore(x);y=restore(y)
    verify(t,i,x,y)
    return x,y

def verify(t,i,x,y):
    if len(x)!=4 or len(y)!=4 or not all(type(j)is int and 1<=j<=CAP for j in x+y):
        raise ValueError('not in positive world')
    if [k for k in range(4)if x[k]!=y[k]]!=[i]:raise ValueError('not a single coordinate')
    a=eval_tree(t,x);b=eval_tree(t,y)
    if a is None or b is None or a==b:raise ValueError('not separated')
    return a,b

def test():
    n=m=largest=0
    for t in trees(0,4):
        n+=1
        for p in permutations(range(4)):
            def tr(z):
                if type(z)is int:return p[z]
                return z[0],tr(z[1]),tr(z[2])
            tree=tr(t)
            for i in range(4):
                x,y=witness(tree,i);a,b=verify(tree,i,x,y)
                largest=max(largest,*x,*y);m+=1
    if (n,m)!=(320,30720):raise ArithmeticError('enumeration incomplete')
    return dict(ordered_shapes_ops=n,ordered_asts=24*n,positive_pairs=m,largest_used_input=largest,
                support='Independent positive slots; positive exact intermediates; coincidences between slot values permitted.')
if __name__=='__main__':print(test())
