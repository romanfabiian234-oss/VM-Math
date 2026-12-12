"""Inverse premises: distinguish numerical agreement from existence.
The caller supplies the relation AND its roles. No text parser or model.
The exact ratio operator lives in the sibling typed-ratio-stages-r2 package.
"""
from dataclasses import dataclass
from math import gcd,lcm
from d12xsr_quantity_intent import ratio,Intent

@dataclass(frozen=True)
class Solution:
    status:str
    unique_value:int|None
    witnesses:tuple
    reason:str

def _validate(*args):
    if any(type(x)is not int for x in args):raise ValueError('built-in integers required')

def _empty(code):
    return Solution('impossible',None,(),code)

def _unique(v):
    return Solution('unique',v,(v,),'forward_verified')

def partner(*,known,common,multiple):
    """Positive b with gcd(known,b)=common and lcm(known,b)=multiple.

    All three supplied parameters must be positive for any such b.
    """
    _validate(known,common,multiple)
    if min(known,common,multiple)<=0:return _empty('requires_positive_integers')
    if known%common:return _empty('gcd_must_divide_known')
    if multiple%known:return _empty('known_must_divide_lcm')
    a=known//common;b=multiple//known
    if gcd(a,b)!=1:return _empty('noncoprime_reduced_factors')
    result=common*b
    if gcd(known,result)!=common or lcm(known,result)!=multiple:
        raise ArithmeticError('forward gcd/lcm verification failed')
    return _unique(result)

def divisor(*,dividend,quotient,remainder):
    """Positive d with divmod(dividend,d)=(quotient,remainder).

    Euclidean division for positive d; signed dividend and quotient.
    This is not truncation toward zero.
    """
    _validate(dividend,quotient,remainder)
    if remainder<0:return _empty('negative_remainder')
    if quotient==0:
        if dividend!=remainder:return _empty('zero_quotient_requires_equal_remainder')
        examples=(remainder+1,remainder+2)
        if any(divmod(dividend,d)!=(quotient,remainder)for d in examples):
            raise ArithmeticError('forward non-uniqueness verification failed')
        return Solution('nonunique',None,examples,'every_integer_greater_than_remainder')
    step=ratio(dividend-remainder,quotient,Intent.EXACT)
    if step.status!='answer':return _empty('no_integral_divisor')
    result=step.value
    if result<=0:return _empty('requires_positive_divisor')
    if result<=remainder:return _empty('remainder_not_below_divisor')
    if divmod(dividend,result)!=(quotient,remainder):
        raise ArithmeticError('forward quotient/remainder verification failed')
    return _unique(result)
