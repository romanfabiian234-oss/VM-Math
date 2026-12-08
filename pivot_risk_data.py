"""Deterministic synthetic pivot-risk fixtures. Never import at inference."""
from fractions import Fraction as Q
from hashlib import sha256
from random import Random

WIDTH=24
TARGET=30
FAMILIES=("signed_dense","scaled_rows","near_cancel","coprime_den",
          "dependent","inconsistent","oversized_num","oversized_den")
STATUS=dict(zip(FAMILIES,("unique","unique","unique","unique","infinite","none","refuse_input","refuse_input")))


def _width(rows):
    return max(max(v.numerator.bit_length(),v.denominator.bit_length()) for row in rows for v in row)


def _rank(rows):
    m=[list(r) for r in rows];k=0
    for j in range(len(m[0])):
        p=next((i for i in range(k,len(m)) if m[i][j]),None)
        if p is None:continue
        m[k],m[p]=m[p],m[k]
        for i in range(k+1,len(m)):
            if m[i][j]:
                s=m[i][j]/m[k][j];m[i]=[x-s*y for x,y in zip(m[i],m[k])]
        k+=1
    return k


def expected_status(family):
    return STATUS[family]


def _make(n,family,rng):
    def signed():return rng.choice((-5,-4,-3,-2,-1,1,2,3,4,5))
    x=tuple(rng.choice((-3,-2,-1,1,2,3)) for _ in range(n))
    a=[[Q(signed() if j<=i else 0) for j in range(n)] for i in range(n)]
    for i in range(n-1):
        c=signed();a[i]=[v+c*w for v,w in zip(a[i],a[i+1])]
    if family=="near_cancel":
        for i in range(1,n):
            c=rng.choice((-1,1))*(2**rng.randint(13,15)+rng.randint(1,63))
            a[i]=[v+c*w for v,w in zip(a[i],a[0])]
    elif family=="scaled_rows":
        for i in range(n-1):
            k=rng.randint(13,16)
            s=Q(rng.choice((-1,1))*(2**k+rng.randrange(1,256,2)),rng.choice((3,5,7,11,13)))
            a[i]=[s*v for v in a[i]]
    elif family=="coprime_den":
        d=rng.sample((53,59,61,67,71,73,79,83,89,97,101,103),n)
        p=rng.sample((13,17,19,23,29,31,37,41),n)
        x=tuple(v*q for v,q in zip(x,d));a=[[v/(d[j]*p[i]) for j,v in enumerate(row)] for i,row in enumerate(a)]
    rows=[tuple(r+[sum(v*t for v,t in zip(r,x))]) for r in a]
    if family in ("dependent","inconsistent"):
        c=Q(signed(),rng.choice((3,5,7)));t=tuple(c*u-v for u,v in zip(rows[0],rows[1]))
        if family=="inconsistent":t=(*t[:-1],t[-1]+Q(rng.choice((-1,1)),11))
        rows[-1]=t
    elif family in ("oversized_num","oversized_den"):
        z=2**WIDTH+rng.randrange(1,32,2)
        factor=Q(-z) if family=="oversized_num" else Q(-1,z)
        rows[-1]=tuple(v*factor for v in rows[-1])
    rng.shuffle(rows)
    return tuple(rows)


def cases(split):
    """48 train, or 24 held originals plus their 24 row permutations."""
    if split not in ("train","held"):raise ValueError("split must be train or held")
    out=[]
    for n in (4,5,6):
        for family in FAMILIES:
            for j in range(2 if split=="train" else 1):
                key=f"pivot-risk-v1/{split}/{n}/{family}/{j}"
                rng=Random(int.from_bytes(sha256(key.encode()).digest(),"big"))
                rows=_make(n,family,rng);status=expected_status(family)
                if status=="refuse_input":
                    if _width(rows)<=WIDTH:raise ValueError("oversized control was not oversized")
                else:
                    if _width(rows)>WIDTH:raise ValueError("admission scope")
                    r=_rank(tuple(row[:-1] for row in rows));ra=_rank(rows)
                    observed="none" if ra>r else "unique" if r==n else "infinite"
                    if status!=observed:raise ValueError("incorrect original synthetic case label")
                out.append((key,family,rows))
                if split=="held":
                    p=list(range(n));rng.shuffle(p);other=tuple(rows[i] for i in p)
                    if other==rows:other=rows[1:]+rows[:1]
                    if other==rows:raise ValueError("nontrivial permutation required")
                    out.append((key+"/perm",family,other))
    return out
