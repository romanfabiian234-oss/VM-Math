"""Fuse repeated independent swap events when intervening edges commute."""
from fractions import Fraction as Q

from affine_slice import rational


def fold(actions,size):
    if type(size) is not int or not 1<=size<=128:
        raise ValueError('invalid size')
    out=[]
    last={}
    for a,b,w in actions:
        p=rational(w)
        if any(type(x) is not int or not 0<=x<size for x in (a,b)) or a==b or not 0<=p<=1:
            raise ValueError('invalid swap')
        if not p:
            continue
        a,b=min(a,b),max(a,b)
        j=last.get(a)
        if j is not None and last.get(b)==j and out[j][:2]==(a,b):
            old=out[j][2]
            out[j]=(a,b,old+p-2*old*p)
        else:
            j=len(out)
            out.append((a,b,p))
        last[a]=last[b]=j
    return tuple(row for row in out if row[2])


def fold_product(actions,size,*,bit_cap=8192):
    """Degree-one parity in product form; None at a bounded exactness cap."""
    if (type(size) is not int or not 1<=size<=128 or
        type(bit_cap) is not int or bit_cap<1):
        raise ValueError('invalid size or resource cap')
    out=[]
    last={}
    for a,b,w in actions:
        p=rational(w)
        if any(type(x) is not int or not 0<=x<size for x in (a,b)) or a==b or not 0<=p<=1:
            raise ValueError('invalid swap')
        if not p:
            continue
        a,b=min(a,b),max(a,b)
        num=p.denominator-2*p.numerator
        den=p.denominator
        if not num:
            den=1
        elif den%2==0:
            num,den=num//2,den//2
        pos=last.get(a)
        if pos is not None and last.get(b)==pos and out[pos][:2]==(a,b):
            u,v=out[pos][2:]
            num,den=(u*num,v*den) if u and num else (0,1)
            out[pos]=(a,b,num,den)
        else:
            pos=len(out)
            out.append((a,b,num,den))
        last[a]=last[b]=pos
        if max(abs(num).bit_length(),den.bit_length())>bit_cap:
            return None
    return tuple((a,b,Q(den-num,2*den)) for a,b,num,den in out if den!=num)
