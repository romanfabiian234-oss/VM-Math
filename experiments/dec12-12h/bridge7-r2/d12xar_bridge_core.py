"""Exact finite interoperability checks using only compiled tables and observed terminals."""
from itertools import permutations,product
from functools import lru_cache
import d12xar_ssa_compile as A
import d12xar_stack_compile as B
N=tuple(range(7))
ORDER=('minus','plus','times')
MAPS=tuple(permutations(N))
CYCLE=tuple((x,(x+1)%7)for x in N)
NOVEL=tuple((a,b)for a,b in product(N,repeat=2)if a!=b and (a,b)not in CYCLE and(b,a)not in CYCLE)
assert len(NOVEL)==28 and all(sum(i==x for i,j in NOVEL)==sum(j==x for i,j in NOVEL)==4 for x in N)

def _kind(t):
    if len(t)!=49 or set(t)!=set(N):raise ValueError('not a complete table')
    if any(t[i*7+j]!=t[j*7+i]for i,j in product(N,repeat=2)):return 'minus'
    if any(all(t[i*7+j]==i for j in N)for i in N):return 'times'
    return 'plus'

def operations(dest):
    if not isinstance(dest,B.Compiled):raise TypeError('compiled table')
    d={_kind(dest.values[49*i:49*(i+1)]):7+i for i in range(3)}
    if set(d)!=set(ORDER):raise ValueError('not three recognized families')
    return d

def isomorphisms(source,dest):
    """All operation-ID-free ordered-table isomorphisms, deduplicating A's three role copies.
    No assumption of exposed arithmetic labels. A complete map must transport the SET of
    ternary operation graphs to B, preserving left/right order.
    """
    if type(source)is not bytes or len(source)!=450 or max(source[:441])>6 or max(source[441:])>2:raise ValueError('payload')
    left={source[i:i+49]for i in range(0,441,49)}
    right={dest.values[i:i+49]for i in range(0,147,49)}
    if len(left)!=len(right)or len(left)!=3:raise ValueError('operation families')
    # Commutativity and existence of absorber are invariant under isomorphism.
    match={_kind(t):t for t in right}
    if len(match)!=3 or set(_kind(t)for t in left)!=set(match):raise ValueError('unsupported family')
    pairs=[(x,match[_kind(x)])for x in sorted(left)]
    return tuple(m for m in MAPS if all(m[x[7*i+j]]==y[7*m[i]+m[j]]for x,y in pairs for i in N for j in N))

def table(dest,op):
    if type(op)is not int or op not in (7,8,9):raise ValueError('opcode')
    return dest.values[49*(op-7):49*(op-6)]
def cell(source,prompt):
    if type(prompt)is not tuple or len(prompt)!=4:raise ValueError('prompt arity')
    x,y,o,r=prompt
    if type(o)is not int or o not in (7,8,9)or type(r)is not int or r not in N:raise ValueError('invalid terminal wrapper')
    return (A.execute(source,x),A.execute(source,y),o,r)
def run(dest,add,m,c):
    i,j,o,r=c
    return dest.execute((m[i],m[j],o,r,add))
def constraints(source,dest,train):
    """Collapse shifted terminal presentations to consistent binary equations.
    This does not expose a bridge entry or select any hidden world.
    """
    add=operations(dest)['plus'];rows={}
    for prompt,z in train:
        if type(z)is not int or z not in N:raise ValueError('label')
        i,j,o,r=cell(source,prompt)
        ys=[v for v in N if dest.transition(v,r,add)==z]
        if len(ys)!=1:raise ValueError('output context not injective')
        if rows.setdefault((i,j,o),ys[0])!=ys[0]:return None
    return tuple((*c,y)for c,y in sorted(rows.items()))
def solve(dest,rows):
    if rows is None:return ()
    facts=[(i,j,table(dest,o),z)for i,j,o,z in rows]
    return tuple(m for m in MAPS if all(t[7*m[i]+m[j]]==z for i,j,t,z in facts))
def path_solve(dest,rows):
    """Fast independent control for this specific oriented, connected difference path.
    Start at each possible source-0 image, propagate, then check every constraint.
    Refuse outside the family; no generic uniqueness assumption.
    """
    if rows is None:return ()
    sub=operations(dest)['minus'];edges={(i,j,o):z for i,j,o,z in rows};out=[]
    if not all((i,i+1,sub)in edges for i in range(6)):raise ValueError('missing path')
    for init in N:
        m=[init]
        for i in range(6):
            options=[b for b in N if dest.transition(m[-1],b,sub)==edges[i,i+1,sub]]
            if len(options)!=1:raise ValueError('difference is not a Latin square')
            m.append(options[0])
        if len(set(m))==7 and all(dest.transition(m[i],m[j],o)==z for i,j,o,z in rows):
            out.append(tuple(m))
    return tuple(out)
def possible(dest,add,worlds,c):
    return frozenset(run(dest,add,m,c)for m in worlds)
def decide(answers):
    if not answers:return 'inconsistent',None
    if len(answers)>1:return 'abstain',None
    return 'unique',next(iter(answers))
