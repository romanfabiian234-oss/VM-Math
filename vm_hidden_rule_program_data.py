"""Independent offline factor labels for bounded hidden conditional rules.

All compatible *syntactic* triples are retained, even when multiple triples
have the same behavior. This file is training supervision, not a runtime
inference fallback; it reads no fixtures.
"""
from functools import lru_cache
from itertools import permutations, product


GUARDS = tuple(
    (i, j, k, subtract, use_zero, relation)
    for i, j, k in permutations(range(3))
    for subtract in (False, True)
    if subtract or i < j
    for use_zero in (True, False)
    for relation in range(3)
)
PROGRAMS = tuple(
    (g, left, right)
    for g in range(len(GUARDS))
    for left in range(8)
    for right in range(8)
    if left != right
)
_DOMAIN = tuple(product(range(-2, 3), repeat=3))
_INDEX = {x: i for i, x in enumerate(_DOMAIN)}
_LABELS = tuple(range(-7, 8))
_ALL = (1 << len(PROGRAMS)) - 1
assert len(GUARDS) == 54 and len(PROGRAMS) == 3024


def _position(x):
    try:
        x = tuple(x)
    except TypeError as exc:
        raise ValueError('expected three integer inputs') from exc
    if len(x) != 3 or any(type(q) is not int or q < -2 or q > 2 for q in x):
        raise ValueError('input outside the fixed integer cube')
    return x


def _factors(program):
    try:
        g, left, right = program
    except (TypeError, ValueError) as exc:
        raise ValueError('expected (guard,true_arm,false_arm)') from exc
    if any(type(q) is not int for q in (g,left,right)):
        raise ValueError('factor IDs must be integers')
    if not (0 <= g < len(GUARDS) and 0 <= left < 8 and 0 <= right < 8 and left != right):
        raise ValueError('factor IDs outside grammar or duplicate arms')
    return g,left,right


def _routes(g, x):
    i,j,k,subtract,use_zero,relation=GUARDS[g]
    a,b,c=x[i],x[j],x[k]
    lhs=a-b if subtract else a+b
    rhs=0 if use_zero else c
    flag=(lhs < rhs) if relation==0 else (lhs <= rhs) if relation==1 else (lhs==rhs)
    arms=(a+c,a-c,b+c,b-c,b-a,c+1,1-c,a-1)
    return flag,arms


def execute(program, x):
    """Offline exact execution of a single labeled program."""
    g,left,right=_factors(program)
    flag,arms=_routes(g,_position(x))
    return arms[left if flag else right]


@lru_cache(maxsize=1)
def _masks():
    # Each bit represents one factor triple; behavior-equivalent bits are
    # deliberately not merged. Precompute guard/arm values once per input.
    out=[]
    for x in _DOMAIN:
        routes=tuple(_routes(g,x) for g in range(len(GUARDS)))
        hit=[0]*len(_LABELS)
        for i,(g,left,right) in enumerate(PROGRAMS):
            flag,arms=routes[g]
            value=arms[left if flag else right]
            hit[value+7]|=1<<i
        assert sum(q.bit_count() for q in hit)==len(PROGRAMS)
        out.append(tuple(hit))
    return tuple(out)


def support(demos):
    """All compatible (guard,true_arm,false_arm) tuples in manifest order.

    A well-formed but inconsistent observation set returns (). Malformed
    evidence raises ValueError rather than being labeled contradictory.
    """
    masks=_masks()
    keep=_ALL
    for row in demos:
        try:
            x,y=row
        except (TypeError,ValueError) as exc:
            raise ValueError('expected an observation [input,output]') from exc
        if type(y) is not int or y not in _LABELS:
            raise ValueError('output outside the fixed observation range')
        keep &= masks[_INDEX[_position(x)]][y+7]
    out=[]
    while keep:
        bit=keep & -keep
        out.append(PROGRAMS[bit.bit_length()-1])
        keep-=bit
    return tuple(out)
