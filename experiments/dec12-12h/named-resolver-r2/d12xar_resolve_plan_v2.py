"""Opt-in exact named-plan diagnostic. No parser, generated probes, or ranking.

See README for the closed input contract. Integers at internal stages and
in optional probe responses use canonical units, not display units.
"""
from dataclasses import dataclass
import re
import d12xar_dimensions as D
import d12xar_ordered_code as Q
import d12xar_ordered_five as F
import d12xar_orbit_chart as C

if Q.P!=C.PATHS or Q.P!=D.PLANS:raise RuntimeError('chart ordering mismatch')
# axis tag and exact display-to-base multiplier. These product types are
# an explicit contract, not inferences based on dimensional equality.
_UNITS={'one':(None,1),'apple':(0,1),'pear':(1,1),'minute':(2,1),
        'hour':(2,60),'cent':(3,1),'dollar':(3,100)}
_TAGS=('lt','eq','gt')
def _vec(unit):
    return None if unit is None else tuple(int(i==_UNITS[unit][0])for i in range(4))
def _seq(x,n=None):
    if type(x)is not tuple or(n is not None and len(x)!=n):raise ValueError('tuple or arity')
    return x
def _name(s):
    if type(s)is not str or not re.fullmatch('[a-z][a-z0-9_]*',s):raise ValueError('identifier')
    return s
def _slots(x):
    if len(set(map(_name,_seq(x,3))))!=3:raise ValueError('three distinct slot names')
    return x
def _unit(u):
    if u is not None and(type(u)is not str or u not in _UNITS):raise ValueError('unsupported unit')
    return u
@dataclass(frozen=True)
class Result:
    status:str
    goal:str
    branch:str|None=None
    answer:int|None=None
    classes:tuple=()
    canonical:int|None=None
    decoded:int|None=None
@dataclass(frozen=True)
class Trial:
    rows:tuple
    branch:str|None
    response:int|str

@dataclass(frozen=True)
class Evidence:
    slots:tuple
    goal:str
    base_output:str|None
    compare:tuple|None
    branch:str|None
    alphabet:str
    budget:int
    trials:tuple
    same_function:bool

def _bindings(rows):
    byname={};duplicate=False
    for row in _seq(rows):
        name,n,u=_seq(row,3)
        _name(name);_unit(u)
        if type(n)is not int:raise ValueError('exact signed integer')
        if name in byname:duplicate=True
        byname[name]=n,u
    return byname,duplicate

def _value(byname,name):
    n,u=byname[name]
    return n*_UNITS[u][1]

def _tag(byname,guard):
    if not guard:return 'always'
    a,b=(_value(byname,k)for k in guard)
    return 'lt'if a<b else'eq'if a==b else'gt'

def _evidence(e,byname,slots,goal,output,guard,tag):
    unsupported='unsupported_evidence';wrong='evidence_scope_mismatch'
    if type(e)is not Evidence or e.same_function is not True:return unsupported
    if any(v is None for v in (e.slots,e.goal,e.base_output,e.branch,e.alphabet,e.budget,e.trials)):return unsupported
    if _slots(e.slots)!=slots or _name(e.goal)!=goal:return wrong
    comp=()if e.compare is None else tuple(map(_name,_seq(e.compare,2)))
    if comp!=guard:return wrong
    _unit(e.base_output)
    if type(e.branch)is not str or e.branch!=tag:return wrong
    if output is None or any(byname[k][1]is None for k in slots):return unsupported
    if _UNITS[e.base_output]!=(_UNITS[output][0],1):return wrong
    if type(e.alphabet)is not str or e.alphabet not in ('raw','symbol'):raise ValueError('response alphabet')
    if type(e.budget)is not int or e.budget not in (0,1):raise ValueError('error bound')
    word=[]
    for probe,t in zip(Q.POSITIVE,_seq(e.trials,9),strict=True):
        if t is None:
            word.append(None);continue
        if type(t)is not Trial or t.branch is None or t.rows is None or t.response is None:return unsupported
        if type(t.branch)is not str or t.branch!=tag:return wrong
        world,duplicate=_bindings(t.rows)
        if duplicate or goal in world:return wrong
        for k in slots+guard:
            if k not in world or world[k][1]is None:return unsupported
            if _vec(world[k][1])!=_vec(byname[k][1]):return wrong
            if k not in slots and _value(world,k)!=_value(byname,k):return wrong
        if tuple(_value(world,k)for k in slots)!=probe or _tag(world,guard)!=tag:return wrong
        word.append(t.response)
    if all(v is None for v in word):return unsupported
    # No code lookup until the actual guard and canonical coordinates of
    # every observed trial have been checked. No trial response generation.
    _,groups=(Q.decode if e.alphabet=='raw'else F.decode_symbols)(tuple(word),e.budget)
    return frozenset(Q.algebra(g[0])for g in groups)

def solve(rows,slots,goal,output_unit,branches,*,compare=None,evidence=None):
    """Return one conservative typed reading. All names and plans caller supplied."""
    _slots(slots);_name(goal);_unit(output_unit)
    guard=()if compare is None else tuple(map(_name,_seq(compare,2)))
    menu={}
    for item in _seq(branches):
        label,programs=_seq(item,2)
        if type(label)is not str or label not in (_TAGS if guard else ('always',))or label in menu:
            raise ValueError('branch tag')
        if not _seq(programs):raise ValueError('empty program list')
        for p in programs:D.constraints(p)
        menu[label]=programs
    if not menu:raise ValueError('empty branch table')
    byname,duplicate=_bindings(rows)
    observed=None
    def early(s):return Result(s,goal)
    if duplicate:return early('duplicate_binding')
    if goal in byname or goal in slots or goal in guard:return early('goal_conflict')
    if any(id not in byname for id in slots+guard):return early('missing_reference')
    if guard:
        u,v=(byname[k][1]for k in guard)
        if u is None or v is None:return early('unknown_unit')
        if _UNITS[u][0]!=_UNITS[v][0]:return early('guard_unit_mismatch')
    tag=_tag(byname,guard)
    def result(status,classes=(),canonical=None,answer=None):
        return Result(status,goal,tag,answer,classes,canonical,None if observed is None else len(observed))
    if tag not in menu:return result('missing_branch')
    selected=menu[tag]
    if evidence is not None:
        verdict=_evidence(evidence,byname,slots,goal,output_unit,guard,tag)
        if type(verdict)is str:return result(verdict)
        observed=verdict
        selected=tuple(p for p in selected if Q.algebra(p)in observed)
        if not selected:return result('inconsistent_evidence')
    dimensions=tuple(_vec(byname[s][1])for s in slots)+(_vec(output_unit),)
    # Unknown exponents are existential for reporting possible candidates
    # only. They never license execution or silently set a scale to 1.
    kept=[p for p in selected if D.allows(p,dimensions)]
    ids=tuple(dict.fromkeys(map(Q.algebra,kept)))
    if not kept:return result('incompatible_units')
    if None in dimensions:return result('unknown_unit',ids)
    # Selecting by point legality or equal numeric answers would leak a
    # semantic choice. Keep *all* declared domain interpretations first.
    if len(ids)>1:return result('ambiguous',ids)
    x=tuple(_value(byname,k)for k in slots)
    outputs={C.execute(p,x)for p in kept}
    if len(outputs)!=1:raise ArithmeticError('alias consistency failure')
    n=outputs.pop()
    if n is None:return result('undefined',ids)
    value,rem=divmod(n,_UNITS[output_unit][1])
    if rem:return result('inexact_display',ids,n)
    return result('solved',ids,n,value)

