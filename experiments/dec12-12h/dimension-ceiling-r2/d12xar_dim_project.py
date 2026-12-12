"""Partial dimension coordinates: simultaneous ideal assignment and independently
checkable projection test for the three-leaf dimension-only grammar.
"""
import d12xar_dimensions as D
from functools import lru_cache

@lru_cache(None)
def projected_rows(p,bits):
    """Eliminate hidden coordinates; equations on visible slots, zero elsewhere."""
    if type(bits)is not int or not 0<=bits<=15:raise ValueError('bits')
    rows=D.constraints(p)
    visible=[k for k in range(4)if (bits>>k)&1]
    hidden=[k for k in range(4)if k not in visible]
    # Pivot in hidden columns first. Unpivoted visible-column constraints
    # with no hidden entries are exactly the eliminated equations.
    perm=hidden+visible;loc=[perm.index(i)for i in range(4)]
    matrix,_=D.rref(tuple(tuple(r[i]for i in perm)for r in rows))
    return tuple(tuple(row[i]for i in loc)for row in matrix if not any(row[:len(hidden)]))

@lru_cache(None)
def projection(bits):
    if type(bits)is not int or not 0<=bits<=15:raise ValueError('bits')
    rows=[projected_rows(q,bits)for q in D.PLANS]
    result=[]
    for p in D.PLANS:
        full=D.assignment(p)
        reading=tuple(v if (bits>>k)&1 else None for k,v in enumerate(full))
        allow=tuple(D.allows(q,reading)for q in D.PLANS)
        tests={r:all(D._dot(e,a)==0 for e in r for a in zip(*full,strict=True))for r in set(rows)}
        if allow!=tuple(tests[r]for r in rows):raise ArithmeticError('projection/propagation disagreement')
        result.append(allow)
    return tuple(result)

def verify():
    table=[projection(bits)for bits in range(16)]
    if table[-1]!=D.atlas():raise ArithmeticError('full projection')
    assert all(all(map(all,table[b]))for b in (0,1,2,4,8))
    edges=0
    for b in range(16):
        for k in range(4):
            if (b>>k)&1:continue
            for old,new in zip(table[b],table[b|(1<<k)],strict=True):
                assert all(u or not v for u,v in zip(old,new,strict=True))
                edges+=len(old)
    return dict(projection_cells=16*144*144,monotone_edges=edges,admitted_by_bits=[sum(map(sum,a))for a in table])

if __name__=='__main__':print(verify())
