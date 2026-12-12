"""Exact numeric content, distinct from source provenance.

Programs contain two formal inputs x,y and one third position. Family 0 or 1
copies a physical input into that position; 2,3,4,7,12,60 fills it with that
fixed integer. Each formal position appears once, and both operations use
signed integers with exact division. Equality requires identical definedness
AND outputs for every signed x,y. Not a parser or evidence of referent identity.

Soundness of each initial class follows from d12s_bound_alias_classes for the
two aliases, and from substitution into d12s_integer_plan_extended for each
constant. Each extra identification below is the identity (a + a) = (a * 2)
followed by the SAME operation on the same b. This preserves exact division
and zero-divisor checks in either direction. Twelve such correspondences
reduce the class count by eleven: doubling either factor of xy agrees.
Complete separation of every remaining class pair by concrete nonnegative
input witnesses proves that no further signed or unsigned merge is possible.
"""
from itertools import permutations,product
from functools import lru_cache
from collections import defaultdict
import d12s_bound_alias_classes as alias
import d12s_integer_plan_extended as formal

FAMILIES=(0,1,2,3,4,7,12,60)
PLANS=tuple(pos+(u,v)for pos in permutations(range(3))for u in range(4)for v in range(6))
def _initial(family,p):
    if family<=1:return ('alias',alias.key(family,p))
    return ('constant',family,formal.key(p))
def _build():
    redirects={}
    for a in (0,1):
        b=1-a
        for op in range(6):
            copied=_initial(a,(a,2,b,0,op))
            doubled=_initial(2,(a,2,b,2,op))
            if redirects.setdefault(copied,doubled)!=doubled:raise ArithmeticError('inconsistent doubling bridge')
    if len(redirects)!=11:raise ArithmeticError('incorrect bridge count')
    labels={};seen={}
    for pair in product(FAMILIES,PLANS):
        old=_initial(*pair);new=redirects.get(old,old)
        labels[pair]=seen.setdefault(new,len(seen))
    if len(labels)!=1152 or len(seen)!=554:raise ArithmeticError('unexpected catalog')
    return labels
_TABLE=_build()
def key(family,plan):
    """Integer class independent of provenance within this precise grammar only."""
    if type(family)is not int or family not in FAMILIES:raise ValueError('invalid two-slot family')
    if type(plan)not in (list,tuple)or len(plan)!=5 or any(type(x)is not int for x in plan):raise ValueError('invalid two-slot plan')
    p=tuple(plan)
    if (family,p)not in _TABLE:raise ValueError('invalid plan; expected a permutation of 0,1,2 then op 0..3 and root 0..5')
    return _TABLE[family,p]
def evaluate(family,p,x,y):
    key(family,p)
    if type(x)is not int or type(y)is not int:raise ValueError('expected signed integer values')
    values=x,y,(x,y)[family]if family<=1 else family
    i,j,k,u,v=p
    def op(a,t,b):
        if t==0:return a+b
        if t==1:return a-b
        if t==2:return a*b
        return a//b if b and a%b==0 else None
    mid=op(values[i],u,values[j])
    if mid is None:return None
    return op(mid,v,values[k]) if v<4 else op(values[k],1 if v==4 else 3,mid)
def verify(worlds):
    """Finite worlds certify separation, never equality."""
    worlds=tuple(worlds)
    if any(type(x)is not int or type(y)is not int or min(x,y)<0 for x,y in worlds):raise ValueError('nonnegative separator required')
    groups=defaultdict(set)
    for (f,p),idx in _TABLE.items():groups[idx].add(tuple(evaluate(f,p,x,y)for x,y in worlds))
    if any(len(v)!=1 for v in groups.values()):raise ArithmeticError('within-class contradiction')
    if len(set(next(iter(v))for v in groups.values()))!=554:raise ArithmeticError('incomplete witnesses')
    return dict(programs=len(_TABLE),classes=len(groups),separated_pairs=len(groups)*(len(groups)-1)//2,worlds=len(worlds))
