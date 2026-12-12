"""Exact possible/certain first wins for partially specified unit readings.

Use with sibling fixed-rank-reachability-r2/d12xar_orbit_chart.py.
Caller supplies readings, never inferred from a prompt. No default changes.
"""
from dataclasses import dataclass
import d12xar_dimensions as D
import d12xar_orbit_chart as C

if C.PATHS!=D.PLANS:raise RuntimeError('plan ordering mismatch')
_ROWS=tuple(D.constraints(p)for p in C.PATHS)
_IDS=tuple(tuple(int(i==k)for k in range(4))for i in range(4))

@dataclass(frozen=True)
class Choice:
    index:int|None
    exponents:tuple
    answer:int|None

@dataclass(frozen=True)
class Case:
    compatible:bool
    witnesses:tuple
    # (blocked_path, earlier_forced_path) pairs, including a possible
    # blocked no-winner target. Ineligible arithmetic is removed earlier.
    blocked:tuple
    impossible:tuple

@dataclass(frozen=True)
class Envelope:
    status:str
    cases:tuple
    winners:tuple
    certain_index:int|None
    certain_number:int|None

def _facts(reading,width):
    if type(reading)is not tuple:raise ValueError('tuple of independent assignments required')
    result={};conflict=False
    for item in reading:
        if type(item)is not tuple or len(item)!=2:raise ValueError('expected (index,vector)')
        i,v=item
        if type(i)is not int or not 0<=i<=3 or type(v)is not tuple or len(v)!=width or any(type(x)is not int for x in v):
            raise ValueError('expected slot 0..3 and exact integer unit vector')
        if i in result and result[i]!=v:conflict=True
        result[i]=v
    return None if conflict else result

def _slice(rows,facts,width):
    # Allowed constraints are only the equations of ONE three-leaf tree
    # plus coordinate assignments. Eliminate with unit integer pivots.
    # Every nonzero pivot must be ±1 here; fail closed if ever extended.
    z=(0,)*width
    m=[r+z for r in rows]+[_IDS[i]+v for i,v in facts.items()]
    leads=[]
    for k in range(4):
        j=len(leads)
        h=next((i for i in range(j,len(m))if m[i][k]),None)
        if h is None:continue
        m[j],m[h]=m[h],m[j]
        if m[j][k]==-1:m[j]=tuple(-a for a in m[j])
        if m[j][k]!=1:raise ArithmeticError('non-unit pivot outside supported integer system')
        for i,row in enumerate(m):
            if i!=j and row[k]:m[i]=tuple(x-row[k]*y for x,y in zip(row,m[j],strict=True))
        leads.append(k)
    if any(any(row[4:])for row in m[len(leads):]):return None
    origin=[z]*4
    for j,k in enumerate(leads):origin[k]=m[j][4:]
    basis=[]
    for k in range(4):
        if k in leads:continue
        b=list(_IDS[k])
        for j,l in enumerate(leads):b[l]=-m[j][k]
        basis.append(tuple(b))
    return tuple(origin),tuple(basis)

def _holds(rows,w):
    return all(not D._dot(c,column)for c in rows for column in zip(*w,strict=True))

def _test(line,previous):
    """Return either one directly replayable witness or a forced blocker."""
    origin,basis=line
    for j in previous:
        if _holds(_ROWS[j],origin)and all(not D._dot(c,b)for b in basis for c in _ROWS[j]):
            return None,j
    # Perturb the first exponent axis, keeping all other axes fixed.
    # Any earlier not-forced system can hit this curve at most d times:
    # at least one of its equations is a nonzero polynomial of degree <=d.
    for t in range(len(previous)*len(basis)+1):
        w=tuple((v[0]+sum((t**k)*b[i]for k,b in enumerate(basis,1)),)+v[1:]for i,v in enumerate(origin))
        if all(not _holds(_ROWS[j],w)for j in previous):return w,None
    raise ArithmeticError('integer avoidance proof violated')

def _case(facts,width,order,answer):
    if facts is None:return Case(False,(),(),())
    kept=[];blocks=[];empty=[]
    # A later copy of the exact same dimension system cannot win.
    # Retain all previous *distinct* systems, regardless of win status.
    previous={}
    for i in (*order,None):
        rows=()if i is None else _ROWS[i]
        line=_slice(rows,facts,width)
        if line is None:empty.append(i);continue
        w,block=_test(line,tuple(previous.values()))
        if w is None:blocks.append((i,block))
        else:
            actual=next((j for j in order if D.allows(C.PATHS[j],w)),None)
            if i!=actual or any(w[k]!=u for k,u in facts.items()):raise ArithmeticError('witness replay failed')
            kept.append(Choice(i,w,answer[i]if i is not None else None))
        previous.setdefault(rows,i)
    if not kept:raise ArithmeticError('compatible assignment without outcome')
    return Case(True,tuple(kept),tuple(blocks),tuple(empty))

def analyze(values,scores,readings,*,axes=1):
    """Find possible winners over the UNION of supplied readings.

    values: exact signed integer triple. scores: 144 finite Python int/
    float scores or None (disabled). readings: nonempty tuple of alternatives.
    Each alternative is a tuple of (slot, vector) assignments, slot 3 = goal.
    Missing slots independently range over Z**axes. Duplicate conflicting
    facts make a particular reading incompatible; malformed inputs raise.
    """
    if type(values)is not tuple or len(values)!=3 or any(type(a)is not int for a in values):
        raise ValueError('signed integer triple required')
    if type(axes)is not int or axes<1:raise ValueError('positive integer number of axes required')
    if type(readings)is not tuple or not readings:raise ValueError('nonempty tuple of readings required')
    priority=C.ranking(scores,len(C.PATHS));answer=tuple(C.execute(p,values)for p in C.PATHS)
    order=tuple(i for i in priority if answer[i]is not None)
    cases=tuple(_case(_facts(r,axes),axes,order,answer)for r in readings)
    choices=[v for c in cases for v in c.witnesses];wins=tuple(dict.fromkeys(v.index for v in choices))
    numbers={v.answer for v in choices}
    status=('incompatible_readings'if not wins else
            'no_winner'if wins==(None,)else
            'may_abstain'if None in wins else
            'certain_path'if len(wins)==1 else 'ambiguous_paths')
    return Envelope(status,cases,wins,wins[0]if status=='certain_path'else None,
                    next(iter(numbers))if len(numbers)==1 and None not in numbers else None)
