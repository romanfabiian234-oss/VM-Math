"""Three narrow proof rules on independently signed integer coordinates.
No inference that either attachment contract is the intended reading.
"""
from itertools import product

def identify(n,ops,once,assignments):
    # Recognition on ALL admitted sequences, never just marginal link sets.
    if type(once)!=bool or type(n)!=int:return None
    words=frozenset(assignments)
    if (n,tuple(ops),once)==(3,(3,2,0,3),False):
        if words=={(1,2,3,2,i,j,5,0) for i,j in product((1,4),repeat=2) if 4 in (i,j)}:
            # r0=x1/x2, r1=r0*x2, r2=i+j, y=r2/x0.
            # Keep r0 definedness even if it would cancel numerically.
            return 'exact_roundtrip'
    if (n,tuple(ops),once)==(6,(2,2,0,3,3),True):
        if words=={(1,3,2,4,6,7,8,i,9,j)for i,j in ((0,5),(5,0))}:
            # If N/a and (N/a)/b are exact then N=abq. Conversely
            # N=abq ensures both exact for nonzero a,b. Symmetric.
            return 'two_exact_divisors'
    if (n,tuple(ops),once)==(5,(2,2,2,3),True):
        if words=={(0,i,5,j,6,4,7,3)for i,j in ((1,2),(2,1))}:
            # Three unrestricted multiplications, then same divisor.
            return 'product_permutation'
    return None

def value(label,x):
    if label=='exact_roundtrip':
        if not x[2] or x[1]%x[2]:return None
        a,b=2*x[1],x[0]
    elif label=='two_exact_divisors':
        a,b=x[1]*x[3]+x[2]*x[4],x[0]*x[5]
    elif label=='product_permutation':
        a,b=x[0]*x[1]*x[2]*x[4],x[3]
    else:raise ValueError('outside these proofs')
    return a//b if b and a%b==0 else None

def regression():
    import d12xar_attachment_core as C
    examples=(
        ((6,12,3),((12,3,3,4),(4,2,3,12),(12,0,12,24),(24,3,6,4)),False),
        ((2,3,5,7,11,2),((3,2,7,21),(5,2,11,55),(21,0,55,76),(76,3,2,38),(38,3,2,19)),True),
        ((3,5,5,7,14),((3,2,5,15),(15,2,5,75),(75,2,14,1050),(1050,3,7,150)),True))
    result={}
    for x,steps,once in examples:
        a=C.Attachments(x,steps,once=once)
        words=tuple(a.assignments())
        label=identify(len(x),a.ops,once,words)
        assert label and not identify(len(x),a.ops,once,words[:-1])
        assert not identify(len(x),a.ops,not once,words)
        total=valid=0
        for point in product(range(-2,3),repeat=len(x)):
            y=value(label,point)
            for seq in words:
                assert C.execute(point,a.ops,seq)[0]==y
                total+=1;valid+=int(y is not None)
        result[label]=dict(words=len(words),total=total,defined=valid)
    assert value('exact_roundtrip',(2,1,2)) is None  # 2*x1/x0 alone is 1
    assert value('two_exact_divisors',(2,3,5,7,11,0)) is None
    assert value('product_permutation',(1,2,3,0,4)) is None
    return result
if __name__=='__main__':print(regression())
