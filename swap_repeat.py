"""Exact exponentiation of repeated independent stochastic swap blocks."""
from functools import reduce
from fractions import Fraction as Q
from math import gcd,lcm
from swap_probability import distribution,Distribution


def normalize(a,d):
    g=reduce(gcd,(z for r in a for z in r),d)
    return (a,d) if g==1 else (tuple(tuple(z//g for z in r) for r in a),d//g)


def multiply(x,y):
    a,d=x
    b,e=y
    bt=tuple(zip(*b))
    out=tuple(tuple(sum(u*v for u,v in zip(r,c) if u and v) for c in bt) for r in a)
    return normalize(out,d*e)


def repeats(size,block,query,iterations,*,bit_cap=8192):
    """Model redraws independent choices each repetition; shared flags do not apply."""
    if (type(size) is not int or not 1<=size<=14 or type(query) is not int or not 0<=query<size or
        type(iterations) is not int or not 0<=iterations<=1_000_000_000 or type(bit_cap) is not int or bit_cap<1):
        raise ValueError('bounded matrix size, iterations or query required')
    block=tuple(block)
    rows=[distribution(size,block,(q,),bit_cap=bit_cap) for q in range(size)]
    if any(r.status!='exact' for r in rows):
        return Distribution('unresolved',{},0,0)
    table=tuple(tuple(x.masses.get((j,),Q(0)) for j in range(size)) for x in rows)
    d=lcm(*(v.denominator for row in table for v in row))
    matrix=normalize(tuple(tuple(int(x*d) for x in row) for row in table),d)
    vector=((tuple(int(query==j) for j in range(size)),),1)
    transitions=0
    while iterations:
        if iterations&1:
            vector=multiply(vector,matrix)
            transitions+=1
            if vector[1].bit_length()>bit_cap:
                return Distribution('unresolved',{},size,transitions)
        iterations>>=1
        if iterations:
            matrix=multiply(matrix,matrix)
            transitions+=1
            if matrix[1].bit_length()>bit_cap:
                return Distribution('unresolved',{},size,transitions)
    a,k=vector
    return Distribution('exact',{(j,):Q(z,k) for j,z in enumerate(a[0]) if z},size,transitions)
