"""When can unit labels distinguish number links in a known marker DAG?

All input dimensions are granted together; selected output stages may
also be granted. No interpretation of natural text or unknown physical
values. Pin a single independent integer exponent per physical input.
"""
from fractions import Fraction
from math import lcm

def sub(a,b,s=-1):
    return tuple(x+s*y for x,y in zip(a,b,strict=True))

def dot(a,b):
    return sum(x*y for x,y in zip(a,b,strict=True))

def systems(n,ops,seq):
    if type(n)!=int or not 3<=n<=6 or type(ops)!=tuple or not 1<=len(ops)<=6:
        raise ValueError('shape')
    if type(seq)!=tuple or len(seq)!=2*len(ops):raise ValueError('length')
    if any(type(k)!=int or k not in range(4) for k in ops):raise ValueError('opcode')
    if any(type(a)!=int or not 0<=a<n+t//2 for t,a in enumerate(seq)):raise ValueError('reference')
    if not set(range(n,n+len(ops)-1))<=set(seq):raise ValueError('disconnected')
    forms=[tuple(int(i==j)for j in range(n))for i in range(n)]
    equations=[]
    for i,k in enumerate(ops):
        a,b=(forms[j]for j in seq[2*i:2*i+2])
        if k in (0,1):equations.append(sub(a,b));forms.append(a)
        else:forms.append(sub(a,b,1 if k==2 else -1))
    return tuple(equations),tuple(forms[n:])

def integer_columns(n,rows):
    """Spanning over Q, not necessarily a saturated Z basis."""
    a=[tuple(map(Fraction,r))for r in rows]
    piv=[]
    for j in range(n):
        k=len(piv)
        q=next((i for i in range(k,len(a))if a[i][j]),None)
        if q is None:continue
        a[k],a[q]=a[q],a[k];d=a[k][j]
        a[k]=tuple(z/d for z in a[k])
        for i in range(len(a)):
            if i!=k and a[i][j]:a[i]=sub(a[i],a[k],-a[i][j])
        piv.append(j)
    cols=[]
    for j in range(n):
        if j in piv:continue
        col=[Fraction(int(i==j))for i in range(n)]
        for i,pos in enumerate(piv):col[pos]=-a[i][j]
        den=lcm(*(c.denominator for c in col))
        v=tuple(int(c*den)for c in col)
        if any(dot(r,v) for r in rows):raise ArithmeticError('basis')
        cols.append(v)
    return tuple(cols)

LEVELS=('none','input','goal','stages')
def compatibility(n,systems_list,reference):
    """A mask bit set means the rival is unavoidable for every assignment.
    Includes the reference itself; indices are supplied graph positions.
    """
    eq,val=systems_list[reference];cols=integer_columns(n,eq)
    others=[]
    for rows,out in systems_list:
        gaps=tuple(sub(a,b)for a,b in zip(val,out,strict=True))
        others.append(((),rows,rows+gaps[-1:],rows+gaps))
    rows=set(r for levels in others for r in levels[-1])
    projected={r:tuple(dot(r,c)for c in cols)for r in rows}
    base=2+max((abs(v)for a in projected.values()for v in a),default=0)
    # A nonzero projection polynomial cannot vanish at base:
    # strip its initial zero coefficients and reduce modulo base.
    assignment=tuple(sum(base**i*c[j]for i,c in enumerate(cols))for j in range(n))
    seen={r:dot(r,assignment)for r in rows}
    if any(bool(seen[r])!=any(projected[r])for r in rows):
        raise ArithmeticError('witness failure')
    if any(seen[r]for r in eq):raise ArithmeticError('reference failure')
    masks=[]
    for k in range(4):
        mask=sum(1<<i for i,levels in enumerate(others)if not any(seen[r]for r in levels[k]))
        if not mask>>reference&1 or (k and mask&~masks[-1]):raise ArithmeticError('implication')
        masks.append(mask)
    return tuple(masks),assignment,cols

