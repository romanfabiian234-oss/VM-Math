"""Exact equivalence guards for sqrt(A) + s sqrt(B) = c."""
import argparse
import random
from fractions import Fraction as F
from pathlib import Path
from experiment_queue import atomic
from research_radical_domain_v670 import rational_sqrt


def transformed(a,b,s,c):
    t=a-b-c*c
    return t*t==4*c*c*b


def guarded(a,b,s,c):
    if a<0 or b<0:
        return False
    if not c:
        return a==b if s==-1 else a==0 and b==0
    t=a-b-c*c
    # Preserve the sign of the isolated radical after the first squaring.
    if t*(-s*c)<0 or not transformed(a,b,s,c):
        return False
    # Preserve the sign of c - s sqrt(B) before the first squaring.
    return (c>=0 and c*c>=b) if s==1 else (c>=0 or b>=c*c)


def direct(a,b,s,c):
    if a<0 or b<0:
        return False
    if c==0 and s==-1:
        return a==b
    r,q=rational_sqrt(a),rational_sqrt(b)
    return r is not None and q is not None and r+s*q==c


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--threads', type=int)
    p.add_argument('--out', type=Path, required=True)
    a=p.parse_args()
    rng=random.Random(671)
    checked=bad_unchecked=bad_no_sign=accepted_valid=0
    for i in range(4500):
        s=rng.choice((-1,1))
        if i%3==0:
            r,q=F(rng.randrange(12),rng.randrange(1,9)),F(rng.randrange(12),rng.randrange(1,9))
            av,bv,c=r*r,q*q,r+s*q
            if i%2:
                c=-c
        else:
            av,bv,c=(F(rng.randrange(-4,12),rng.randrange(1,7)) for _ in range(3))
        expected=direct(av,bv,s,c)
        got=guarded(av,bv,s,c)
        assert got==expected,(av,bv,s,c)
        checked+=1
        accepted_valid+=expected
        bad_unchecked+=transformed(av,bv,s,c) and not expected
        bad_no_sign+=(av>=0 and bv>=0 and transformed(av,bv,s,c) and not expected)
    # Author example solved at p=9 after isolating the two square roots.
    # Here A=p-5, B=p, s=+1, c=5: transformed t=-30 and 900=100p.
    assert guarded(F(4),F(9),1,F(5))
    assert not guarded(F(4),F(9),1,F(-5))
    assert guarded(F(2),F(2),-1,F(0))
    assert not guarded(F(2),F(2),1,F(0))
    atomic(a.out,dict(route='double_radical_exact_signs',rationals_checked=checked,
        accepted_exact=accepted_valid,unconditional_squared_false_admissions=bad_unchecked,
        radicand_domain_alone_false_admissions=bad_no_sign,
        manually_typed_author_example=[9],sign_flip_same_polynomial_empty=True))


if __name__=='__main__':
    main()
