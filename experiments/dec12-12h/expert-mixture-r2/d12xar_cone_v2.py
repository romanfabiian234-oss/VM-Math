"""Record-by-record feasibility of nonnegative expert reweighting.

score[p,j] is an already frozen component (finite binary64 or exact int).
There is no intercept adjustment. Weights may vary by input but not path;
w>=0, sum w=1. Score sums and comparisons below are EXACT rationals.
The first path wins ties. Correctness is a union over all target aliases.
"""
from math import gcd,isfinite

def integral(bank):
    if not bank or not bank[0]:raise ValueError('nonempty matrix required')
    width=len(bank[0]);allq=[];den=1
    for row in bank:
        if len(row)!=width:raise ValueError('rectangular matrix')
        gram=[]
        for v in row:
            if type(v)not in (int,float)or(type(v)is float and not isfinite(v)):raise ValueError('finite int/float only')
            a,b=v.as_integer_ratio()
            gram.append((a,b));den=max(den,b)
        allq.append(gram)
    return [tuple(x*(den//d)for x,d in r)for r in allq]
def dot(a,b):
    return sum(x*y for x,y in zip(a,b,strict=True))
def reduceq(x):
    d=gcd(*x)
    return tuple(v//d for v in x)if d else tuple(x)
def problem(mat,i,wrong):
    # For the gold path i to beat every wrong j, require nonnegative
    # margin over j>i, and strict positive margin over j<i (first tie).
    # Other aliases can outrank i without invalidating class success.
    rows=[(j,reduceq([x-y for x,y in zip(mat[i],mat[j])]),int(j<i))for j in wrong]
    rows.append((-1,(1,)*len(mat[i]),1)) # sum w > 0
    return rows
def solve(rows):
    # Maximize t with 0<=sum w<=1 and (w,t)>=0;
    #   -row . w + strict*t <= 0  including sum w >= t.
    # Zero is feasible; optimum positive iff original system feasible.
    # At zero optimum, nonbasic slacks yield a sparse dual blocker.
    p=len(rows[0][1]);n=p+1
    A=[[-v for v in x]+[hard,0]for j,x,hard in rows]
    A.append([1]*p+[0,1])
    N=list(range(n));M=list(range(n,n+len(A)))
    c=[0]*p+[1,0];d=1;steps=0
    while True:
        if c[-1]>0:
            # A feasible positive witness suffices; no margin optimization.
            w=[0]*p
            for idx,row in zip(M,A):
                if idx<p:w[idx]=row[-1]
            return dict(weights=reduceq(w),steps=steps)
        enter=[k for k,v in enumerate(c[:-1])if v>0]
        if not enter:
            dual={rows[col-n][0]:-c[k]for k,col in enumerate(N)if col>=n and c[k]}
            return dict(block=dual,steps=steps)
        e=min(enter,key=N.__getitem__) # Bland to terminate under degeneracy.
        l=None
        for i,row in enumerate(A):
            if row[e]<=0:continue
            if l is None or (row[-1]*A[l][e],M[i])<(A[l][-1]*row[e],M[l]):l=i
        if l is None:raise ArithmeticError('bounded objective unexpectedly unbounded')
        v=A[l];a=v[e]
        # Fraction-free revised dictionary. The common denominator moves
        # from d to a. All displayed integer quotients are exact.
        for r,row in enumerate(A):
            if r==l:continue
            z=row[e]
            out=[(x*a-y*z)//d for x,y in zip(row,v)]
            out[e]=-z;A[r]=out
        z=c[e];c=[(x*a-y*z)//d for x,y in zip(c[:-1],v[:-1])]+[0]
        # Until success the objective constant is zero. A pivot taking
        # a strictly positive step gives positive objective immediately.
        c[-1]=v[-1]*z//d
        c[e]=-z;v[e]=d;d=a
        M[l],N[e]=N[e],M[l];steps+=1
def verify(rows,receipt):
    n=len(rows[0][1])
    if 'weights'in receipt:
        if 'block'in receipt:return False
        w=receipt['weights']
        if len(w)!=n or not all(type(u)is int and u>=0 for u in w):return False
        return all(dot(x,w)>=strict for _,x,strict in rows)
    y=receipt['block']
    if not 1<=len(y)<=n+1:return False
    bank={j:(x,k)for j,x,k in rows}
    if not all(type(j)is int and j in bank and type(v)is int and v>0 for j,v in y.items()):return False
    # A positive combination of required margins is coordinatewise
    # nonpositive and includes a strict term. Impossible under w>=0.
    if not any(bank[j][1]for j in y):return False
    return all(sum(v*bank[j][0][a]for j,v in y.items())<=0 for a in range(n))
def classify(matrix,eligible,targets):
    mat=integral(matrix);n=len(mat)
    if any(type(i)is not int or i<0 or i>=n for i in (*eligible,*targets)):raise ValueError('path')
    if not targets or not set(targets)<=set(eligible):raise ValueError('target not eligible')
    wrong=sorted(set(eligible)-set(targets));checks=[]
    for i in sorted(set(targets)):
        rows=problem(mat,i,wrong)
        proof=solve(rows)
        if not verify(rows,proof):raise ArithmeticError('failed exact certificate')
        checks.append((i,proof))
        if 'weights'in proof:return True,checks
    return False,checks
def winner(matrix,eligible,weights):
    scores=integral(matrix)
    return max(eligible,key=lambda j:(dot(scores[j],weights),-j))
