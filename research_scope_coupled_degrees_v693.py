"""Common vs local witnesses with coupled row and column bounds."""
import argparse
from collections import Counter, deque
from itertools import product
from pathlib import Path
from random import Random
from experiment_queue import atomic
from research_scope_relation_partial_v692 import fast as row_only


def feasible(board, rb, cb, certificate=False):
    nr,nc=len(rb),len(cb)
    s,t=nr+nc,nr+nc+1
    ss,tt=t+1,t+2
    adj=[{} for _ in range(tt+1)]
    bal=[0]*(t+1)
    cell=[]
    def edge(a,b,c):
        adj[a][b]=c;adj[b][a]=0
    def bounded(a,b,l,h):
        assert 0<=l<=h
        bal[a]-=l;bal[b]+=l
        edge(a,b,h-l)
    for i,(lo,hi) in enumerate(rb):
        if lo>hi:return (False,None) if certificate else False
        bounded(s,i,lo,hi)
    for j,(lo,hi) in enumerate(cb):
        if lo>hi:return (False,None) if certificate else False
        bounded(nr+j,t,lo,hi)
    for i,row in enumerate(board):
        for j,b in enumerate(row):
            if b==0:continue
            lo=int(b==1);bounded(i,nr+j,lo,1);cell.append((i,j,lo))
    bounded(t,s,0,nr*nc)
    needed=0
    for u,d in enumerate(bal):
        if d>0:
            edge(ss,u,d);needed+=d
        elif d<0:edge(u,tt,-d)
    delivered=0
    while delivered<needed:
        past={ss:None};todo=deque([ss])
        while todo and tt not in past:
            u=todo.popleft()
            for v,cap in adj[u].items():
                if cap and v not in past:
                    past[v]=u;todo.append(v)
        if tt not in past:break
        v=tt;caps=[]
        while v!=ss:
            u=past[v];caps.append(adj[u][v]);v=u
        push=min(caps);v=tt
        while v!=ss:
            u=past[v];adj[u][v]-=push;adj[v][u]+=push;v=u
        delivered+=push
    ok=delivered==needed
    if not certificate:return ok
    if not ok:return False,None
    mat=[[0]*nc for _ in range(nr)]
    for i,j,l in cell:
        mat[i][j]=l+adj[nr+j][i]
    return True,mat


def scope(board,rb,cb):
    nr,nc=len(rb),len(cb)
    if not feasible(board,rb,cb):return None
    local_possible=feasible(board,[(max(1,a),b) for a,b in rb],cb)
    local_certain=not any(a==0 and feasible(board,[x if i!=j else (0,0) for i,x in enumerate(rb)],cb)
                          for j,(a,b) in enumerate(rb))
    common_possible=False
    for j,(lo,hi) in enumerate(cb):
        if hi==nr and all(row[j]!=0 for row in board):
            common_possible |= feasible(board,rb,[x if i!=j else (nr,nr) for i,x in enumerate(cb)])
    common_certain=not feasible(board,rb,[(a,min(b,nr-1)) for a,b in cb])
    return local_possible,local_certain,common_possible,common_certain


def truth(board,rb,cb):
    n=len(board[0])
    possible=[]
    for row,(a,b) in zip(board,rb):
        possible.append([v for v in product((0,1),repeat=n)
                         if a<=sum(v)<=b and all(x==2 or x==y for x,y in zip(row,v))])
    res=set()
    for mat in product(*possible):
        cols=list(zip(*mat))
        if all(a<=sum(c)<=b for c,(a,b) in zip(cols,cb)):
            res.add((all(any(r) for r in mat),any(all(c) for c in cols)))
    if not res:return None
    return tuple(x for k in (0,1) for x in (any(r[k] for r in res),all(r[k] for r in res)))


def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    C=Counter();rng=Random(693)
    def probe(B,R,D):
        answer=scope(B,R,D)
        assert answer==truth(B,R,D)
        ok,m=feasible(B,R,D,True);assert ok==(answer is not None)
        C['exact_scope_cases']+=1
        approximate=row_only(B,R)
        if not ok:
            C['infeasible']+=1
            C['row_only_misses_infeasibility']+=approximate is not None
            return
        assert all(lo<=sum(x)<=hi for x,(lo,hi) in zip(m,R))
        assert all(lo<=sum(x)<=hi for x,(lo,hi) in zip(zip(*m),D))
        assert all(x==2 or x==y for r,s in zip(B,m) for x,y in zip(r,s))
        C['flow_witnesses_validated']+=1
        C['row_only_disagrees_on_feasible']+=approximate!=answer
        C['changes_shared_possibility']+=approximate[2]!=answer[2]
        C['changes_shared_guarantee']+=approximate[3]!=answer[3]
        C['local_only_guarantee']+=answer[1] and not answer[3]
    bs=[(i,j) for i in range(3) for j in range(i,3)]
    for x in product(range(3),repeat=4):
        for y in product(bs,repeat=4):
            probe((x[:2],x[2:]),y[:2],y[2:])
    for _ in range(1100):
        r=rng.randint(1,3);c=rng.randint(1,4)
        def bound(size,n):
            return [tuple(sorted(rng.choices(range(size+1),k=2))) for _ in range(n)]
        probe([rng.choices(range(3),weights=(1,1,6),k=c) for _ in range(r)],bound(c,r),bound(r,c))
    atomic(a.out,dict(route='coupled_degree_flow_quantified',counts=C,
                    scope='Exact finite bipartite incidence under row and column degree intervals, including fixed cells. Exhaustive ternary 2x2 boards and quotas plus seeded random larger cases. No prose binding.'))
if __name__=='__main__':
    main()
