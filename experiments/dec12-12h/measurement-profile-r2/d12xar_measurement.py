"""When does rescaling the SAME continuous input unit affect an exact path?
Arithmetic only. No natural-language dispatch or change of default semantics.
"""
from fractions import Fraction
from itertools import product
from collections import Counter
from d12xsr_quantity_intent import Intent,ratio

# With a fixed target a*b/c, scale ONLY the two corresponding measured
# quantities b and c. a is in the output's unchanged unit. All positive.
NAMES=('multiply_first','rate_first','scale_first','invert_scale','invert_rate')
def positives(x,k):
    if type(x)not in (list,tuple)or len(x)!=3 or any(type(v)is not int or v<=0 for v in (*x,k)):
        raise ValueError('three strictly positive integers and positive integer scale')
def transformed(x,k):
    positives(x,k)
    a,b,c=x
    return a,k*b,k*c
def contract(x):
    positives(x,1);a,b,c=x
    return ratio(a*b,c,Intent.CONTINUOUS).value
def stages(x):
    # Existing exact caller contract, not integer-truncating intermediates.
    positives(x,1);a,b,c=x
    def exact(u,v):return ratio(u,v,Intent.EXACT).value
    def times(u,v):return None if u is None else u*v
    def divide(u,v):return None if v is None else exact(u,v)
    return exact(a*b,c),times(exact(a,c),b),times(exact(b,c),a),divide(a,exact(c,b)),divide(b,exact(c,a))
def domains(x):
    positives(x,1);a,b,c=x
    divisible=a*b%c==0
    return divisible,a%c==0,b%c==0,divisible and c%b==0,divisible and c%a==0
def audit(x,k):
    t=transformed(x,k)
    base=contract(x);new=contract(t)
    if base!=new:raise ArithmeticError('continuous value changed')
    u,v=stages(x),stages(t)
    for xy,out in [(x,u),(t,v)]:
        if domains(xy)!=tuple(z is not None for z in out)or any(z!=base for z in out if z is not None):
            raise ArithmeticError('definedness mismatch')
    a,b,c=x
    lost=tuple(i for i,(m,n)in enumerate(zip(u,v))if m is not None and n is None)
    gained=tuple(i for i,(m,n)in enumerate(zip(u,v))if m is None and n is not None)
    if lost!=((1,)if a%c==0 and a%(k*c)!=0 else()):raise ArithmeticError('loss')
    if gained!=((4,)if a*b%c==0 and c%a!=0 and k*c%a==0 else()):raise ArithmeticError('gain')
    return lost,gained
def verify():
    out=Counter()
    for a,b,c,k in product(range(1,16),range(1,16),range(1,16),(1,2,3,10,60,1000)):
        loss,gain=audit((a,b,c),k)
        out.update(cases=1,loss=bool(loss),gain=bool(gain),both=bool(loss and gain))
    x=(6,5,3);t=transformed(x,1000)
    assert contract(t)==contract(x)==10 and stages(x)[1]==10 and stages(t)[1]is None
    x=(6,2,3);t=transformed(x,1000)
    assert contract(t)==contract(x)==4 and stages(x)[4]is None and stages(t)[4]==4
    # Whole preconditions are a DIFFERENT problem. Do not cancel one:
    # 5 indivisible pears shared equally among two teams then used for
    # six teams is not validated merely because 5*6/2 is integral.
    assert contract((5,6,2))==15 and stages((5,6,2))[1]is None
    assert contract((5,3,2))==Fraction(15,2)and all(x is None for x in stages((5,3,2)))
    for x,k in [((0,1,2),3),((True,4,5),1),((1,2),1),((1,2,3),False),((1,2,3),0),((1,2,3),-1),((1.,2,3),2)]:
        try:audit(x,k)
        except ValueError:out['reject']+=1
        else:raise AssertionError('malformed input')
    return dict(out)
if __name__=='__main__':print(verify())
