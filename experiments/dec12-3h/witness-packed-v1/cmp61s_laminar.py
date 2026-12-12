"""Min-cost extension for laminar families; explicitly reject crossing groups."""
import argparse,time,resource
from collections import Counter
from pathlib import Path
from random import Random
from experiment_queue import atomic
from cmp61s_subgroup_flow import Network,solve as single
from cmp61s_subgroup import enumerate_mats,count

def score(M,groups,weights):return sum(w*count(M,G) for G,w in zip(groups,weights))
def laminar(groups):
 return all(not (a&b) or a<=b or b<=a for a in groups for b in groups)
def solve(B,R,C,groups,weights):
 nr,nc=len(R),len(C);wanted=[frozenset(g) for g in groups]
 assert all(g and g<=set(range(nr)) for g in wanted)
 assert len(wanted)==len(weights) and all(w>=0 for w in weights)
 if not laminar(wanted):raise ValueError('crossing groups unsupported by flow tree')
 family=sorted(set(wanted+[frozenset(range(nr))]+[frozenset([i]) for i in range(nr)]),key=lambda g:(len(g),tuple(sorted(g))))
 root=frozenset(range(nr));index={g:k for k,g in enumerate(family)}
 w={g:sum(v for h,v in zip(wanted,weights) if h==g) for g in family}
 parent={g:min((h for h in family if g<h),key=len) for g in family if g!=root}
 col0=nr+len(family)*nc;s=col0+nc;t=s+1;ss=s+2;tt=s+3
 N=Network(tt+1);bal=[0]*(t+1);cells=[]
 def node(g,j):return nr+index[g]*nc+j
 def bound(u,v,l,h):
  if l>h:raise ValueError('invalid quota')
  bal[u]-=l;bal[v]+=l;return N.edge(u,v,h-l)
 for i,(l,h) in enumerate(R):bound(s,i,l,h)
 for j,(l,h) in enumerate(C):
  bound(col0+j,t,l,h)
  for g in family:
   u=node(g,j);v=col0+j if g==root else node(parent[g],j)
   N.edge(u,v,len(g)-1);N.edge(u,v,1,w[g])
 for i,row in enumerate(B):
  for j,b in enumerate(row):
   if b:
    l=int(b==1);edge=bound(i,node(frozenset([i]),j),l,1);cells.append((i,j,l,edge))
 N.edge(t,s,nr*nc);want=0
 for i,b in enumerate(bal):
  if b>0:N.edge(ss,i,b);want+=b
  if b<0:N.edge(i,tt,-b)
 opt=N.mincost(ss,tt,want)
 if opt is None:return None
 M=[[0]*nc for _ in R]
 for i,j,l,(u,k) in cells:
  edge=N.a[u][k];M[i][j]=l+N.a[edge[0]][edge[1]][2]
 assert score(M,wanted,weights)==opt
 assert all(l<=sum(row)<=h for row,(l,h) in zip(M,R))
 assert all(l<=sum(col)<=h for col,(l,h) in zip(zip(*M),C))
 assert all(x==2 or x==y for row,mat in zip(B,M) for x,y in zip(row,mat))
 return opt,M

def main():
 p=argparse.ArgumentParser();p.add_argument('--threads',type=int);p.add_argument('--out',required=True,type=Path);p.add_argument('--cases',type=int,default=6000);a=p.parse_args()
 start=time.time();cpu=time.process_time();rng=Random(6104);C=Counter();examples=[]
 for k in range(a.cases):
  nr=rng.randint(2,4);nc=rng.randint(1,4);W=[[rng.randrange(2) for j in range(nc)] for i in range(nr)]
  B=[[x if rng.random()<.3 else 2 for x in row] for row in W]
  def around(vals,limit):return [(rng.randint(0,x),rng.randint(x,limit)) for x in vals]
  if k%2:R=around([sum(r) for r in W],nc);D=around([sum(c) for c in zip(*W)],nr)
  else:
   def bounds(limit,n):return [tuple(sorted(rng.choices(range(limit+1),k=2))) for _ in range(n)]
   R=bounds(nc,nr);D=bounds(nr,nc)
  family=[set(range(nr))]
  for i in range(1,nr):family.append(set(range(i)))
  family += [{i} for i in range(nr)]
  groups=rng.sample(family,rng.randint(1,len(family)));weights=[rng.randint(0,5) for _ in groups]
  mats=enumerate_mats(B,R,D);truth=min((score(M,groups,weights) for M in mats),default=None);z=solve(B,R,D,groups,weights)
  assert (None if z is None else z[0])==truth
  C['cases']+=1;C['feasible']+=bool(mats)
  if mats:
   lower=sum(w*single(B,R,D,g)[0] for g,w in zip(groups,weights))
   if lower<truth:
    C['separate_minima_not_joint']+=1
    if len(examples)<3:examples.append(dict(B=B,R=R,C=D,groups=[sorted(g) for g in groups],weights=weights,separate=lower,joint=truth))
 # A crossing pair must be rejected, not silently forced into a tree.
 try:solve([[2,2]]*3,[(1,1)]*3,[(0,3)]*2,[{0,1},{1,2}],[1,1])
 except ValueError:C['crossing_rejected']+=1
 else:raise AssertionError('crossing accepted')
 atomic(a.out,dict(route='laminar_shared_group_min_cost',counts=C,counterexamples=examples,cpu_s=time.process_time()-cpu,wall_s=time.time()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='Weighted minimum sum of fully shared columns across laminar groups, not arbitrary crossing groups or separate lower bounds. Typed oracle only, no prose model.'))
if __name__=='__main__':main()
