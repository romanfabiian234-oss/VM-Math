"""RX1: exact counts of sign states within zero/one answer substitutions.
Bounds, truth-table scope and missing observations are explicit. No probability model.
"""
def _table(n,i,j,u,v,A,signed,y):
    choices=[]
    for b in range(4):
        val=A+(u if b&1 else -u)-(v if b&2 else -v)
        if (val if signed else abs(val))==y:choices.append(b)
    if not choices:return ((n,n,1),) # contradiction, not malformed input
    if len(choices)==4:return ()
    if len(choices)==3:return None   # nonlinear relation
    b=choices[0];a=b&1;c=b>>1
    if len(choices)==1:return ((i,n,a),(j,n,c))
    diff=b^choices[1]
    if diff==1:return ((j,n,c),)
    if diff==2:return ((i,n,a),)
    return ((i,j,a^c),)

def _compile(n,rows):
    if type(n)is not int or not 2<=n<=8192 or type(rows)is not tuple or len(rows)>16384:
        raise ValueError('size')
    seen=set();groups=[]
    for row in rows:
        if type(row)is not tuple or len(row)!=7 or any(type(q)is not int for q in row[:5]):
            raise ValueError('integer row')
        i,j,u,v,A,signed,y=row;key=(min(i,j),max(i,j))
        if (not 0<=i<n or not 0<=j<n or i==j or key in seen or
            not 0<=u<2**32 or not 0<=v<2**32 or not abs(A)<2**32 or
            type(signed)is not bool or (y is not None and (type(y)is not int or abs(y)>=2**64))):
            raise ValueError('pair, coefficient or response')
        seen.add(key)
        if y is not None:groups.append(_table(n,i,j,u,v,A,signed,y))
    return groups

class _Parity:
    def __init__(self,n):
        self.n=n
        self.parent=list(range(n+1))
        self.size=[1]*(n+1)
        self.color=[0]*(n+1)
        self.undo=[]
    def find(self,j):
        p=self.parent;col=self.color;b=0
        while p[j]!=j:b^=col[j];j=p[j]
        return j,b
    def add(self,group):
        for i,j,a in group:
            u,x=self.find(i);v,y=self.find(j)
            d=a^x^y
            if u==v:
                if d:return False
            else:
                if self.size[u]<self.size[v]:u,v=v,u
                self.undo.append(v)
                self.parent[v]=u;self.color[v]=d
                self.size[u]+=self.size[v]
        return True
    def include(self,groups,l,r):
        for i in range(l,r):
            if not self.add(groups[i]):return False
        return True
    def restore(self,h):
        while len(self.undo)>h:
            j=self.undo.pop();self.size[self.parent[j]]-=self.size[j]
            self.parent[j]=j;self.color[j]=0
    def count(self):
        return 1<<(self.n-len(self.undo))
    def unique(self):
        assert len(self.undo)==self.n
        _,a=self.find(self.n)
        return tuple(1 if self.find(i)[1]^a else -1 for i in range(self.n))

def solve(n,rows,method='rollback'):
    """Counts distinct sign assignments, not corrected words or deletion events.
    Variables use −1/+1; row=(i,j,u,v,A,directed_bool,integer_answer_or_None).
    The physical answer is A+s_i*u−s_j*v if directed, else its absolute value.
    """
    if type(method)is not str or method not in ('rollback','rebuild'):raise ValueError('method')
    groups=_compile(n,rows)
    if None in groups:return {'status':'nonaffine'}
    m=len(groups);ds=_Parity(n);basis=[];shared=[]
    for idx,row in enumerate(groups):
        start=len(ds.undo)
        if not ds.add(row):
            basis.append(row) # entire logical observation, including any successful first pin
            shared.extend(groups[idx+1:])
            clean=0
            break
        if len(ds.undo)>start:basis.append(row)
        else:shared.append(row)
    else:clean=ds.count()
    K=len(basis);assert K<=n+1
    witness=ds.unique()if clean==1 else None
    def result(one):
        total=clean+one
        assert one>=0 and (total!=1 or witness is not None)
        return dict(status='inconsistent' if total==0 else 'unique' if total==1 else 'ambiguous',
            observed=m,candidate_count=K,zero=clean,one=one,total=total,
            deletion_sum=m*clean+one,witness=witness if total==1 else None)
    if not K:return result(0)
    ds.restore(0)
    if not ds.include(shared,0,len(shared)):
        assert not clean
        return result(0)
    if ds.count()==1:
        # Every in-budget state must satisfy all shared equations.
        witness=ds.unique()
        bits=tuple(int(v>0)for v in witness)+(0,)
        miss=sum(any(bits[i]^bits[j]^a for i,j,a in row)for row in basis)
        assert (miss==0)==bool(clean)
        return result(int(miss==1))
    one=0
    def record():
        nonlocal one,witness
        benefit=ds.count()-clean
        if not clean and benefit==1 and not one:witness=ds.unique()
        one+=benefit
    def sweep(l,r):
        if r-l==1:
            record();return
        mid=(l+r)//2;h=len(ds.undo)
        if ds.include(basis,mid,r):sweep(l,mid)
        ds.restore(h)
        if ds.include(basis,l,mid):sweep(mid,r)
        ds.restore(h)
    if method=='rebuild':
        # Strong rebuild: share all noncandidate rows AND the growing prefix.
        for p in range(K):
            h=len(ds.undo)
            if ds.include(basis,p+1,K):record()
            ds.restore(h)
            if not ds.add(basis[p]):break
    else:sweep(0,K)
    return result(one)
