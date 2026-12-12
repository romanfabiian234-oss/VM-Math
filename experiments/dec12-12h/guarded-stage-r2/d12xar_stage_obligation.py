"""Explicit stage obligations for a two-action ordered chart, opt-in.

Callers supply independent physical integer slots and the exact path. No
inference of stock constraints, units, timing, or intended target. No
replacement of missing plans with an alias-equivalent final answer.
"""
from dataclasses import dataclass
from itertools import product
from functools import lru_cache
import d12xar_orbit_chart as E
import d12xar_ordered_code as Q

if E.PATHS!=Q.P:raise RuntimeError('ordered-path mismatch')

PROFILES=('signed','balance','stock','reserve')
GOALS=('first','final','trace')

@dataclass(frozen=True)
class Result:
    status:str
    value:int|tuple|None=None

def _path(p):
    if p is not None and (type(p)is not tuple or len(p)!=5 or not all(type(z)is int for z in p)or p not in Q.P):
        raise ValueError('ordered path')
def _policy(goal,profile):
    if type(goal)is not str or goal not in GOALS:raise ValueError('goal')
    if type(profile)is not str or profile not in PROFILES:raise ValueError('profile')

def evaluate(p,x,*,goal,profile,observed_first=None,required_path=None):
    """Arithmetic result with diagnostics. None input = missing, not zero.

    required_path pins literal operand and instruction order even if
    commutative. An observation checks the first register exactly.
    """
    _path(p);_path(required_path);_policy(goal,profile)
    if type(x)is not tuple or len(x)!=3 or any(u is not None and type(u)is not int for u in x):
        raise ValueError('three physical integer or missing bindings')
    if observed_first is not None and type(observed_first)is not int:raise ValueError('observed first register')
    if p is None:return Result('missing_plan')
    if required_path is not None and p!=required_path:return Result('order_conflict')
    i,j,k,u,v=p
    read=(i,j)if goal=='first'else(i,j,k)
    if any(x[m]is None for m in read):return Result('missing_input')
    if profile!='signed'and any(x[m]<0 for m in read):return Result('input_guard')
    h=E.atom(x[i],x[j],u)
    if h is None:return Result('first_undefined')
    if (profile=='stock'and h<0)or(profile=='reserve'and h<=0):return Result('first_guard')
    if observed_first is not None and h!=observed_first:return Result('observation_conflict')
    if goal=='first':return Result('ok',h)
    y=E.execute(p,x)
    if y is None:return Result('final_undefined')
    if profile!='signed'and y<0:return Result('final_guard')
    return Result('ok',(h,y)if goal=='trace'else y)

def first_key(p):
    i,j,_,u,_=p
    if u in (0,2):i,j=sorted((i,j))
    return i,j,u

def signature(p,*,goal,profile):
    """Proved sufficient for equal values/undefined, not equal reason codes.
    Optional observed-register or order pins are outside this comparison.
    """
    _path(p);_policy(goal,profile)
    if p is None:return None
    h=first_key(p);f=Q.algebra(p)
    if goal=='first':return goal,profile,h
    if goal=='trace':return goal,profile,f,h
    if profile in ('signed','balance'):return goal,profile,f
    i,j,k,u,v=p
    if profile=='stock':
        # On nonnegative inputs the only possibly negative first register
        # is subtraction. For (x-y)-z, final>=0 already implies x-y>=0.
        guard=h if u==1 and v!=1 else None
    elif u==3 and v==3:
        # (a/b)/c and (a/c)/b share signed-exact domain; both intermediary
        # registers are positive iff a>0 there. Not so for a/(b*c) at a=0.
        guard=('positive_numerator',i)
    else:
        guard=h
    return goal,profile,f,guard

def compare(p,q,*,goal,profile):
    """Universal equality OR an explicit separating world OR unresolved.
    No finite grid ever certifies equality.
    """
    a=signature(p,goal=goal,profile=profile)
    b=signature(q,goal=goal,profile=profile)
    if a is None or b is None:return 'unresolved',None
    if a==b:return 'equal',None
    for x in witness_bank():
        if evaluate(p,x,goal=goal,profile=profile).value!=evaluate(q,x,goal=goal,profile=profile).value:
            return 'different',x
    return 'unresolved',None

@lru_cache(maxsize=1)
def witness_bank():
    return tuple(dict.fromkeys((*product((0,1,2,3,4,6),repeat=3),*Q.POSITIVE)))

