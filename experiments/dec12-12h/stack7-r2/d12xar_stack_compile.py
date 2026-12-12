"""Compile a learned finite transition table to a deterministic postfix evaluator.
No lookup by expression. The compiler does not know the arithmetic semantics.
"""
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from itertools import product
KEYS=tuple(product(range(7),range(7),range(7,10)))

@dataclass(frozen=True)
class Compiled:
    values:bytes
    def __post_init__(self):
        if type(self.values)is not bytes or len(self.values)!=147 or max(self.values)>6:raise ValueError('table')
    def transition(self,l,r,op):
        if not(type(l)is type(r)is type(op)is int and 0<=l<7 and 0<=r<7 and 7<=op<10):raise ValueError('instruction')
        return self.values[(op-7)*49+l*7+r]
    def execute(self,tokens):
        if type(tokens)not in (tuple,list):raise ValueError('flat postfix sequence')
        s=[]
        for w in tokens:
            if type(w)is not int or not 0<=w<10:raise ValueError('token')
            if w<7:s.append(w)
            else:
                if len(s)<2:raise ValueError('underflow')
                r=s.pop();l=s.pop();s.append(self.transition(l,r,w))
        if len(s)!=1:raise ValueError('unreduced stack')
        return s[0]
    def verify(self,reference):
        """Reference callback over ALL ordered pairs and operation IDs."""
        for l,r,op in KEYS:
            y=reference(l,r,op)
            if type(y)is not int or self.transition(l,r,op)!=y:raise ValueError('transition mismatch')
        return 147

def compile_logits(rows):
    """Input rows ordered by (operator ID, left ID, right ID), then class.
    Returns compiled table and a conservative mathematical soft depth bound.
    The bound is NOT a floating-point forward-pass guarantee.
    """
    if type(rows)not in (list,tuple)or len(rows)!=147:raise ValueError('rows')
    values=[];gaps=[]
    for row in rows:
        if type(row)not in (list,tuple)or len(row)!=7 or any(type(v)not in (float,int)or(type(v)is float and not isfinite(v))for v in row):
            raise ValueError('bad logits')
        i,j=sorted(range(7),key=row.__getitem__,reverse=True)[:2]
        if row[i]==row[j]:raise ValueError('ambiguous transition')
        values.append(i)
        gaps.append(Fraction(row[i])-Fraction(row[j]))
    gap=min(gaps)
    # Round DOWN before a positive-term Taylor lower bound on exp(gap).
    x=Fraction((gap*1024)//1,1024)
    t=lower=Fraction(1)
    for k in range(1,25):t=t*x/k;lower+=t
    safe=(lower.numerator-1)//(12*lower.denominator)
    return Compiled(bytes(values)),dict(gap_numerator=gap.numerator,gap_denominator=gap.denominator,gap_lower_numerator=x.numerator,
        gap_lower_denominator=x.denominator,safe_soft_operations=safe)
