"""DG3 exact design and bounded decoding of signed/absolute numeric pair answers.
No learned inference, question generation or external contact. Standard library only.
"""
from collections import deque

def validate(n,edges):
    if type(n)is not int or not 2<=n<=32 or type(edges)is not tuple or len(edges)>n*(n-1)//2:
        raise ValueError('size')
    seen=set()
    for row in edges:
        if type(row)is not tuple or len(row)!=5 or any(type(x)is not int for x in row):
            raise ValueError('plain integer edges')
        i,j,u,v,c=row
        if not 0<=i<j<n or not 0<v<u<100 or not 0<=c<2**32 or (i,j)in seen:
            raise ValueError('distinct pair and bounded orientation')
        seen.add((i,j))

def _mask(edges,mask):
    if type(mask)is not int or mask<0 or mask.bit_length()>len(edges):
        raise ValueError('directed edge mask')

def _distance(edges,mask,S):
    # Every crossing changes exactly once, not twice for a directed answer.
    result=0
    for p,(i,j,u,v,c) in enumerate(edges):
        a=(S>>i)&1;b=(S>>j)&1
        result+=int(a!=b or (a and b and (mask>>p)&1))
    return result

def _path(res,s,t):
    parent={s:None};todo=deque([s])
    while todo:
        i=todo.popleft()
        if i==t:
            path=[]
            while i is not None:path.append(i);i=parent[i]
            return path[::-1],None
        for j,c in res[i].items():
            if c>0 and j not in parent:
                parent[j]=i;todo.append(j)
    return None,set(parent)

def _network(n,edges,mask):
    root=n+len(edges);cap=[{}for _ in range(root+1)];weak={}
    def arc(a,b,c):
        cap[a][b]=c;cap[b].setdefault(a,0)
    for p,(i,j,u,v,c)in enumerate(edges):
        if mask>>p&1:
            # One-way from root, never traversable from an endpoint to another.
            arc(root,n+p,1);arc(n+p,i,len(edges)+1);arc(n+p,j,len(edges)+1)
        else:
            arc(i,j,1);arc(j,i,1);weak[i,j]=weak[j,i]=p
    return root,cap,weak

def _check(n,edges,mask,k,extract=False):
    root,cap,weak=_network(n,edges,mask)
    routes=[]
    for t in range(n):
        residual=[r.copy()for r in cap]
        for _ in range(k):
            path,seen=_path(residual,root,t)
            if path is None:
                cut=sum(1<<j for j in range(n)if j not in seen)
                assert cut and _distance(edges,mask,cut)<k
                return cut,None
            for a,b in zip(path,path[1:]):
                residual[a][b]-=1;residual[b][a]+=1
        if not extract:continue
        # Antisymmetric net flow cancels any past opposite weak-edge traversals.
        net=[{j:v-residual[i][j]for j,v in row.items()}for i,row in enumerate(cap)]
        paths=[];used=set()
        for _ in range(k):
            path,_=_path(net,root,t)
            assert path
            for a,b in zip(path,path[1:]):net[a][b]-=1
            p=path[1]-n;at=path[2]
            chain=tuple(weak[a,b]for a,b in zip(path[2:],path[3:]))
            assert mask>>p&1 and not used.intersection((p,)+chain)
            used.update((p,)+chain)
            paths.append((p,at,chain))
        routes.append(tuple(paths))
    return None,tuple(routes)

def design(n,edges,k):
    """Fixed minimum nonnegative upgrade cost, or a cut proving impossibility.
    Bit i of the returned integer mask upgrades input edge i.
    """
    validate(n,edges)
    if type(k)is not int or not 1<=k<=10**6:raise ValueError('required distance')
    all_edges=(1<<len(edges))-1
    for i in range(n):
        if _distance(edges,all_edges,1<<i)<k:
            return dict(status='impossible',cut=1<<i)
    mask=all_edges;reasons=[]
    for p in sorted(range(len(edges)),key=lambda p:(-edges[p][4],p)):
        candidate=mask^(1<<p)
        cut,_=_check(n,edges,candidate,k)
        if cut is None:mask=candidate
        else:reasons.append((p,cut))
    assert all(_distance(edges,mask,S)==k for _,S in reasons)
    return dict(status='ok',mask=mask,cost=sum(c for p,(*_,c)in enumerate(edges)if mask>>p&1),
                kept_tight=tuple(reasons))

def emit(n,edges,mask,signs):
    validate(n,edges);_mask(edges,mask)
    if type(signs)is not tuple or len(signs)!=n or any(type(d)is not int or abs(d)!=1 for d in signs):
        raise ValueError('sign vector')
    out=[]
    for p,(i,j,u,v,c)in enumerate(edges):
        z=u*signs[i]-v*signs[j]
        out.append(z if mask>>p&1 else abs(z))
    return tuple(out)

class Decoder:
    """Trusted fixed plan. Unknown readings are None, not zero. Erasures are counted."""
    def __init__(self,n,edges,mask,errors,erasures):
        validate(n,edges);_mask(edges,mask)
        if any(type(q)is not int or not 0<=q<=10**6 for q in (errors,erasures)):
            raise ValueError('budget')
        k=2*errors+erasures+1
        cut,paths=_check(n,edges,mask,k,True)
        if cut:raise ValueError('insufficient distance',cut)
        self.n=n;self.edges=edges;self.mask=mask;self.routes=paths
        self.errors=errors;self.erasures=erasures
    def decode(self,y):
        """A unique in-budget codeword, or a refusal. Beyond the physical budget,
        even an in-budget codeword may describe the wrong generator.
        """
        if type(y)is not tuple or len(y)!=len(self.edges)or any(
                a is not None and (type(a)is not int or abs(a)>2**128-1)for a in y):
            raise ValueError('bounded answers')
        if y.count(None)>self.erasures:return 'too_many_erasures',None
        anchor=[];rel=[]
        for p,((i,j,u,v,c),a) in enumerate(zip(self.edges,y)):
            event=self.mask>>p&1
            r=0
            if a is not None and (event or a>=0):
                if abs(a)==u-v:r=1
                elif abs(a)==u+v:r=-1
            rel.append(r)
            anchor.append((1 if a>0 else -1)if event and r else 0)
        signs=[]
        for paths in self.routes:
            votes=[]
            for p,start,chain in paths:
                v=anchor[p]
                if self.edges[p][1]==start:v*=rel[p]
                for a in chain:v*=rel[a]
                votes.append(v)
            if votes.count(1)>self.errors:signs.append(1)
            elif votes.count(-1)>self.errors:signs.append(-1)
            else:return 'inconsistent',None
        word=emit(self.n,self.edges,self.mask,tuple(signs))
        if sum(a is not None and a!=b for a,b in zip(y,word))>self.errors:return 'inconsistent',None
        return 'unique',tuple(signs)
