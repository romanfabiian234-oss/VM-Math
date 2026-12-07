"""Apply a local glossary without letting later definitions rewrite history."""
from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import product
import re

from affine_slice import Write,evaluate


OPS=('add','subtract','multiply','divide','set')
N=r'[A-Z][a-z]{1,19}'
A=r'[a-z][a-z0-9]{1,18}'
NUM=r'-?[0-9]{1,8}(?:\.[0-9]{1,5})?'
DEFINE=re.compile(rf'From now on, (?P<alias>{A}) means (?P<op>{"|".join(OPS)})\.')
CALL=re.compile(rf'Apply (?P<alias>{A}) to (?P<reg>{N}) with (?P<num>{NUM})\.')


@dataclass(frozen=True)
class Result:
    status:str
    values:frozenset
    choices:int


def compile_op(dst, k, op):
    if op=='set':
        return Write(dst,(),k)
    if op in ('add','subtract'):
        return Write(dst,((dst,1),),k if op=='add' else -k)
    if op=='multiply':
        return Write(dst,((dst,k),))
    if op=='divide' and k:
        return Write(dst,((dst,1/k),))
    return None


def solve(initial,events,query,*,cap=625,independent=False,prune=False):
    """An unknown alias has a shared but unknown meaning until redefined.

    Each input is a declared command, not arbitrary prose. A zero divide
    is an invalid world, not a reason to infer which alias occurred.
    If any possible world is invalid, return unresolved unless operation
    was explicitly fixed (contradiction under the stated domain).
    """
    if (type(cap) is not int or cap<1 or len(events)>128 or not 1<=len(initial)<=48
        or query not in initial or not all(isinstance(x,str) and re.fullmatch(N,x) for x in initial)):
        return Result('unsupported',frozenset(),0)
    locations={k:i for i,k in enumerate(initial)}
    known={}
    calls=[]
    opaque=set()
    for j,line in enumerate(events):
        if not isinstance(line,str) or len(line)>140:
            return Result('unsupported',frozenset(),0)
        match=DEFINE.fullmatch(line)
        if match:
            known[match['alias']]=match['op']
            continue
        m=CALL.fullmatch(line)
        if not m or m['reg'] not in locations:
            return Result('unsupported',frozenset(),0)
        name=m['alias']
        op=known.get(name)
        key=None if op is not None else (name if not independent else f'{name}:{j}')
        if key is not None:
            opaque.add(key)
        calls.append((locations[m['reg']],Q(m['num']),op,key))
    if prune:
        # Division errors are program-wide even when they would not alter
        # the selected value. Validate before slicing.
        if any(not k and op=='divide' for _,k,op,_ in calls):
            return Result('contradiction',frozenset(),0)
        if any(not k and op is None for _,k,op,_ in calls):
            return Result('unresolved',frozenset(),0)
        dst_query=locations[query]
        retained=[]
        for entry in reversed(calls):
            dst,k,op,key=entry
            if dst!=dst_query:
                continue
            retained.append(entry)
            if op=='set' or (op=='multiply' and not k):
                break
        calls=list(reversed(retained))
        opaque={key for _,_,_,key in calls if key is not None}
    if 5**len(opaque)>cap:
        return Result('unresolved',frozenset(),0)
    vals=set()
    keys=sorted(opaque)
    cases=0
    for assignments in product(OPS,repeat=len(keys)):
        env=dict(zip(keys,assignments))
        actions=[]
        for dst,k,op,key in calls:
            a=compile_op(dst,k,op or env[key])
            if a is None:
                return Result('unresolved' if op is None else 'contradiction',frozenset(),cases)
            actions.append((a,))
        r=evaluate(tuple(initial.values()),actions,locations[query])
        cases+=1
        if r.status=='unresolved':
            return Result('unresolved',frozenset(),cases)
        vals.update(r.values)
    return Result('proved' if len(vals)==1 else 'ambiguous',frozenset(vals),cases)
