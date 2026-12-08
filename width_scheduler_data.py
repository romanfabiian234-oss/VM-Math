"""Independent synthetic Gaussian-width fixtures, not used at inference."""
from fractions import Fraction as Q
from hashlib import sha256
from random import Random

FAMILIES=("small_signed","wide_product","near_cancel","coprime_columns","dependent","inconsistent")
STATUS=dict(zip(FAMILIES,("unique",)*4+("infinite","none")))
INPUT_BITS=24
WORK_BITS=30


def width(rows):
    return max(max(v.numerator.bit_length(),v.denominator.bit_length()) for row in rows for v in row)


def rank(rows):
    a=[list(row) for row in rows];k=0
    for j in range(len(a[0])):
        p=next((i for i in range(k,len(a)) if a[i][j]),None)
        if p is None:continue
        a[k],a[p]=a[p],a[k]
        for i in range(k+1,len(a)):
            if a[i][j]:
                q=a[i][j]/a[k][j];a[i]=[v-q*w for v,w in zip(a[i],a[k])]
        k+=1
    return k


def _make(n,family,rng):
    def nz():return rng.choice((-4,-3,-2,-1,1,2,3,4))
    a=[[Q(nz() if j<=i else 0) for j in range(n)] for i in range(n)]
    x=[rng.choice((-2,-1,1,2)) for _ in range(n)]
    if family=="wide_product":
        k,m=(2**rng.randrange(15,18)+rng.randrange(1,192,2) for _ in range(2))
        a[0][:2]=Q(1),Q(k);a[1][:2]=Q(m),Q(-1)
    elif family=="near_cancel":
        k=2**rng.randrange(20,22)+rng.randrange(1,128,2);d=rng.choice((-1,1))
        a[0][:2]=Q(k),Q(k+d);a[1][:2]=Q(k-d),Q(k)
    elif family=="coprime_columns":
        p=rng.sample((127,131,137,139,149,151,157,163,167,173,179),n)
        r=rng.sample((17,19,23,29,31,37,41),n)
        a=[[v/Q(p[j]*r[i]) for j,v in enumerate(row)] for i,row in enumerate(a)]
        x=[v*p[j] for j,v in enumerate(x)]
    else:
        for i in range(n-1):
            c=Q(nz(),rng.choice((1,2,3)));a[i]=[v+c*w for v,w in zip(a[i],a[i+1])]
    rows=[tuple([*row,sum(v*t for v,t in zip(row,x))]) for row in a]
    if family in ("dependent","inconsistent"):
        c=Q(nz(),rng.choice((3,5,7)));q=tuple(c*v-w for v,w in zip(rows[0],rows[1]))
        rows[-1]=q if family=="dependent" else (*q[:-1],q[-1]+Q(nz(),11))
    rng.shuffle(rows)
    return tuple(rows)


def cases(split):
    """36 train parents, or 18 held parents plus 18 fixed row permutations."""
    if split not in ("train","held"):raise ValueError("expected train or held")
    out=[]
    for n in (4,5,6):
        for family in FAMILIES:
            for j in range(2 if split=="train" else 1):
                key=f"width-schedule-v1/{split}/{n}/{family}/{j}"
                rng=Random(int.from_bytes(sha256(key.encode()).digest(),"big"))
                a=_make(n,family,rng)
                if width(a)>=INPUT_BITS:raise ValueError("input width out of synthetic contract")
                r=rank(tuple(row[:-1] for row in a));ra=rank(a)
                observed="none" if ra>r else "unique" if r==n else "infinite"
                if STATUS[family]!=observed:raise ValueError("invalid offline rank promise")
                out.append((key,family,a))
                if split=="held":
                    p=list(range(n));rng.shuffle(p);b=tuple(a[i] for i in p)
                    if a==b:b=a[1:]+a[:1]
                    if a==b:raise ValueError("ineffective permutation")
                    out.append((key+"/perm",family,b))
    return out
