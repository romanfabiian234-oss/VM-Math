"""Self-contained opt-in typed witness evaluator; standard library only.
Intervals and arbitrary cardinality sets are explicit. Unknown is not infeasible.
Legacy tie fallback prevents a witnessed tail regression. No prose parsing or learning.
"""
from itertools import product
from math import prod
from heapq import heappush, heappop
from functools import partial
from collections import Counter


def normalize(B,R,C,G,W,domain_kind='interval'):
 if not isinstance(B,(list,tuple)) or not B or not isinstance(B[0],(list,tuple)) or not B[0]:raise ValueError('nonempty rectangular board required')
 nr,nc=len(B),len(B[0])
 if any(not isinstance(row,(list,tuple)) or len(row)!=nc or any(type(v) is not int or v not in (0,1,2) for v in row) for row in B):raise ValueError('ternary integer cells required')
 if domain_kind not in ('interval','set'):raise ValueError('explicit domain kind required')
 def domains(Q,n,limit):
  if not isinstance(Q,(list,tuple)) or len(Q)!=n:raise ValueError('quota shape')
  out=[]
  for q in Q:
   if not isinstance(q,(list,tuple,set,frozenset)) or not q or any(type(v) is not int for v in q):raise ValueError('integer quota domain')
   if domain_kind=='interval':
    if not isinstance(q,(list,tuple)) or len(q)!=2 or not 0<=q[0]<=q[1]<=limit:raise ValueError('degree interval')
    out.append(tuple(range(q[0],q[1]+1)))
   else:
    if any(not 0<=v<=limit for v in q):raise ValueError('degree set range')
    out.append(tuple(sorted(set(q))))
  return out
 RS,CS=domains(R,nr,nc),domains(C,nc,nr)
 if not isinstance(G,(list,tuple)) or not G or not isinstance(W,(list,tuple)) or len(G)!=len(W):raise ValueError('groups and weights shape')
 merged={}
 for g,w in zip(G,W):
  if not isinstance(g,(list,tuple,set,frozenset)) or not g or any(type(i) is not int or not 0<=i<nr for i in g):raise ValueError('nonempty group row indices')
  if type(w) is not int or w<0:raise ValueError('nonnegative integer weight')
  mask=sum(1<<i for i in set(g));merged[mask]=merged.get(mask,0)+w
 return [list(r) for r in B],RS,CS,[(m,w) for m,w in merged.items() if w]

def verify_world(B,RS,CS,terms,world,value):
 if len(world)!=len(B) or any(len(row)!=len(B[0]) or any(type(v)is not int or v not in (0,1) for v in row) for row in world):return False
 if any(b!=2 and b!=v for row,wrow in zip(B,world) for b,v in zip(row,wrow)):return False
 if any(sum(row) not in ds for row,ds in zip(world,RS)) or any(sum(col) not in ds for col,ds in zip(zip(*world),CS)):return False
 return value==sum(w for col in zip(*world) for g,w in terms if (sum(v<<i for i,v in enumerate(col))&g)==g)

def domain_dp(B,R,C,G,W,domain_kind='interval',state_budget=500000,transition_budget=10000000,pattern_budget=1000000):
 try:
  if any(type(n)is not int or n<0 for n in (state_budget,transition_budget,pattern_budget)):raise ValueError('nonnegative integer budgets')
  B,RS,CS,terms=normalize(B,R,C,G,W,domain_kind)
 except (ValueError,TypeError,IndexError) as e:return dict(status='invalid',reason=str(e))
 nr,nc=len(B),len(B[0]);unknown=lambda reason,**kw:dict(status='bounded_unknown',lower=0,upper=None,world=None,reason=reason,**kw)
 # Refuse before exponential mask enumeration, not after memory use.
 patterns=[];pattern_visits=0
 for j in range(nc):
  ones=sum((B[i][j]==1)<<i for i in range(nr));free=[i for i in range(nr) if B[i][j]==2]
  if pattern_visits+(1<<len(free))>pattern_budget:return unknown('pattern_budget',pattern_visits=pattern_visits)
  ps=[]
  for v in range(1<<len(free)):
   pattern_visits+=1;mask=ones|sum(((v>>k)&1)<<i for k,i in enumerate(free))
   if mask.bit_count() in CS[j]:ps.append((tuple(mask>>i&1 for i in range(nr)),sum(w for g,w in terms if mask&g==g),mask))
  if not ps:return dict(status='infeasible',backend='domain_dp',proof='no_legal_column',column=j)
  patterns.append(ps)
 order=sorted(range(nc),key=lambda j:(len(patterns[j]),j));patterns=[patterns[j] for j in order]
 # Suffix cardinality possibilities are row-independent *relaxations*; exact holes retained.
 reachable=[[1]*nr for _ in range(nc+1)]
 for j in range(nc-1,-1,-1):
  for i in range(nr):
   bits={p[0][i] for p in patterns[j]};z=reachable[j+1][i];reachable[j][i]=(z if 0 in bits else 0)|(z<<1 if 1 in bits else 0)
 viable=[[0]*nr for _ in range(nc+1)]
 for j in range(nc+1):
  for i in range(nr):
   viable[j][i]=sum(1<<count for count in range(nc+1) if any(v>=count and (reachable[j][i]>>(v-count))&1 for v in RS[i]))
 if any(not x&1 for x in viable[0]):return dict(status='infeasible',backend='domain_dp',proof='row_domain_impossible')
 states={(0,)*nr:(0,0)};trans=0;peak=1
 for j,ps in enumerate(patterns):
  nxt={}
  for counts,(cost,path) in states.items():
   for bits,c,mask in ps:
    trans+=1
    if trans>transition_budget:return unknown('transition_budget',transitions=trans,peak_states=peak)
    new=tuple(x+y for x,y in zip(counts,bits))
    if any(not (viable[j+1][i]>>v)&1 for i,v in enumerate(new)):continue
    cand=cost+c
    if new not in nxt or cand<nxt[new][0]:nxt[new]=(cand,path|(mask<<(nr*order[j])))
    if len(nxt)>state_budget:return unknown('state_budget',transitions=trans,peak_states=len(nxt))
  states=nxt;peak=max(peak,len(states))
  if not states:return dict(status='infeasible',backend='domain_dp',proof='exhausted_exact_states',transitions=trans,peak_states=peak)
 value,path=min(states.values());world=[[path>>(nr*j+i)&1 for j in range(nc)] for i in range(nr)]
 assert verify_world(B,RS,CS,terms,world,value)
 return dict(status='exact',value=value,world=world,backend='domain_dp',transitions=trans,peak_states=peak,pattern_visits=pattern_visits)

class FastNetwork:
 def __init__(self,n):self.a=[[]for _ in range(n)];self.stats={'dijkstra_runs':0,'relaxations':0}
 def edge(self,u,v,cap,cost=0):
  if any(type(x)is not int for x in (u,v,cap,cost))or not 0<=u<len(self.a)or not 0<=v<len(self.a)or cap<0:raise ValueError('invalid integer edge')
  # Self loops require shifted reverse index in the same adjacency list.
  k=len(self.a[u]);j=len(self.a[v]);self.a[u].append([v,j+(u==v),cap,cost]);self.a[v].append([u,k,0,-cost]);return u,k
 def mincost(self,s,t,want):
  n=len(self.a)
  if any(type(x)is not int for x in (s,t,want))or not 0<=s<n or not 0<=t<n or s==t or want<0:raise ValueError('invalid flow request')
  potential=[0]*n
  # Original objective arcs are nonnegative in VM-Math, but explicit other callers may not be.
  if any(cap and c<0 for adj in self.a for _,_,cap,c in adj):
   d=[None]*n;d[s]=0
   for iteration in range(n):
    change=False
    for u,adj in enumerate(self.a):
     if d[u]is None:continue
     for v,_,cap,c in adj:
      if cap and(d[v]is None or d[u]+c<d[v]):d[v]=d[u]+c;change=True
    if not change:break
    if iteration==n-1:raise ValueError('reachable negative cycle unsupported')
   potential=[x if x is not None else 0 for x in d]
  cost=flow=0
  while flow<want:
   d=[None]*n;d[s]=0;p=[None]*n;heap=[(0,s)];self.stats['dijkstra_runs']+=1
   while heap:
    dist,u=heappop(heap)
    if d[u]!=dist:continue
    for k,(v,rev,cap,c)in enumerate(self.a[u]):
     if not cap:continue
     reduced=c+potential[u]-potential[v]
     if reduced<0:raise ValueError('infeasible reduced-cost potential')
     candidate=dist+reduced
     if d[v]is None or candidate<d[v]:d[v]=candidate;p[v]=(u,k);heappush(heap,(candidate,v));self.stats['relaxations']+=1
   if p[t]is None:return None
   for i,di in enumerate(d):
    if di is not None:potential[i]+=di
   cur=t;arcs=[]
   while cur!=s:
    u,k=p[cur];arcs.append((u,k));cur=u
    assert len(arcs)<=n
   push=min([want-flow]+[self.a[u][k][2]for u,k in arcs]);unit=sum(self.a[u][k][3]for u,k in arcs)
   for u,k in arcs:
    e=self.a[u][k];e[2]-=push;self.a[e[0]][e[1]][2]+=push
   flow+=push;cost+=push*unit
  return cost

class LegacyNetwork:
    def __init__(self,n):self.a=[[] for _ in range(n)]
    def edge(self,u,v,cap,cost=0):
        a=[v,len(self.a[v]),cap,cost];b=[u,len(self.a[u]),0,-cost]
        self.a[u].append(a);self.a[v].append(b);return (u,len(self.a[u])-1)
    def mincost(self,s,t,want):
        n=len(self.a);cost=0;flow=0
        while flow<want:
            d=[float('inf')]*n;d[s]=0;p=[None]*n
            for _ in range(n-1):
                changed=False
                for u,adj in enumerate(self.a):
                    if d[u]==float('inf'):continue
                    for k,(v,rev,cap,c) in enumerate(adj):
                        if cap and d[u]+c<d[v]:d[v]=d[u]+c;p[v]=(u,k);changed=True
                if not changed:break
            if p[t] is None:return None
            cur=t;arcs=[]
            while cur!=s:
                u,k=p[cur];arcs.append((u,k));cur=u
                assert len(arcs)<=n
            push=min([want-flow]+[self.a[u][k][2] for u,k in arcs])
            for u,k in arcs:
                e=self.a[u][k];e[2]-=push;self.a[e[0]][e[1]][2]+=push
            flow+=push;cost+=push*d[t]
        return cost

class CertifiedNetwork(FastNetwork):
 def __init__(self,n):super().__init__(n);self.original=[]
 def edge(self,u,v,cap,cost=0):
  h=super().edge(u,v,cap,cost);self.original.append((u,v,cap,cost,h[1]));return h
 def certificate(self,s,t,want):
  edges=[];balance=[0]*len(self.a);cost=0
  for u,v,cap,c,k in self.original:
   f=cap-self.a[u][k][2];edges.append([u,v,cap,c,f]);balance[u]-=f;balance[v]+=f;cost+=f*c
  sent=-balance[s];assert balance[t]==sent
  if sent<want:
   reach={s};changed=True
   while changed:
    changed=False
    for u in list(reach):
     for v,_,cap,c in self.a[u]:
      if cap and v not in reach:reach.add(v);changed=True
   assert t not in reach
   return dict(kind='mincut',n=len(self.a),s=s,t=t,want=want,sent=sent,edges=edges,cut=sorted(reach))
  potentials=[0]*len(self.a)
  for iteration in range(len(self.a)):
   changed=False
   for u,adj in enumerate(self.a):
    for v,_,cap,c in adj:
     if cap and potentials[v]>potentials[u]+c:potentials[v]=potentials[u]+c;changed=True
   if not changed:break
   if iteration==len(self.a)-1:raise ValueError('negative residual cycle contradicts optimum')
  return dict(kind='optimal',n=len(self.a),s=s,t=t,want=want,sent=sent,edges=edges,cost=cost,potentials=potentials)

def verify_network(p):
 try:
  n,s,t,want,sent=(p[k]for k in('n','s','t','want','sent'))
  if any(type(x)is not int for x in(n,s,t,want,sent))or not 0<=s<n or not 0<=t<n or s==t or not 0<=sent<=want:return False
  bal=Counter();cost=0
  for e in p['edges']:
   if len(e)!=5 or any(type(x)is not int for x in e):return False
   u,v,cap,c,f=e
   if not 0<=u<n or not 0<=v<n or not 0<=f<=cap:return False
   bal[u]-=f;bal[v]+=f;cost+=f*c
  expected={s:-sent,t:sent}
  if {k:v for k,v in bal.items() if v}!={k:v for k,v in expected.items() if v}:return False
  if p['kind']=='optimal':
   if sent!=want or type(p['cost'])is not int or cost!=p['cost']or len(p['potentials'])!=n or any(type(x)is not int for x in p['potentials']):return False
   dual=p['potentials']
   return all((f==cap or c+dual[u]-dual[v]>=0)and(f==0 or -c+dual[v]-dual[u]>=0)for u,v,cap,c,f in p['edges'])
  if p['kind']=='mincut':
   if any(type(x)is not int or not 0<=x<n for x in p['cut']):return False
   cut=set(p['cut'])
   return sent<want and s in cut and t not in cut and sum(cap for u,v,cap,c,f in p['edges']if u in cut and v not in cut)<want
  return False
 except(KeyError,TypeError,ValueError,IndexError):return False

def score(M,groups,weights):
    return sum(w*sum(all(M[i][j] for i in group) for j in range(len(M[0]))) for group,w in zip(groups,weights))
def laminar(groups):
    return all(not(a&b) or a<=b or b<=a for a in groups for b in groups)


def fold(B,R,C,groups,weights,network_class=FastNetwork,proof=False):
 nr,nc=len(R),len(C);groups=[frozenset(g) for g in groups]
 assert all(g and g<=set(range(nr)) for g in groups) and len(groups)==len(weights)
 assert all(isinstance(w,int) and w>=0 for w in weights)
 constant=0;families=[];costs=[];stats=Counter()
 for j in range(nc):
  w={}
  for g,value in zip(groups,weights):
   if not value:continue
   if any(B[i][j]==0 for i in g):stats['zero_terms']+=1;continue
   U=frozenset(i for i in g if B[i][j]==2)
   if not U:constant+=value;stats['constant_terms']+=1
   else:w[U]=w.get(U,0)+value;stats['linear_terms' if len(U)==1 else 'residual_terms']+=1
  if not laminar(w):return dict(status='unsupported_crossing',stats=stats)
  family=sorted(set(w)|{frozenset(range(nr))}|{frozenset([i]) for i in range(nr)},key=lambda g:(len(g),tuple(sorted(g))))
  families.append(family);costs.append(w)
 nodes={};nextid=nr
 for j,family in enumerate(families):
  for g in family:nodes[j,g]=nextid;nextid+=1
 col0=nextid;s=col0+nc;t=s+1;ss=s+2;tt=s+3
 N=(CertifiedNetwork if proof else network_class)(tt+1);bal=[0]*(t+1);cells=[]
 def bound(u,v,l,h):
  assert 0<=l<=h
  bal[u]-=l;bal[v]+=l;return N.edge(u,v,h-l)
 for i,(l,h) in enumerate(R):bound(s,i,l,h)
 root=frozenset(range(nr))
 for j,((l,h),family,w) in enumerate(zip(C,families,costs)):
  bound(col0+j,t,l,h)
  for g in family:
   target=col0+j if g==root else nodes[j,min((x for x in family if g<x),key=len)]
   u=nodes[j,g];N.edge(u,target,len(g)-1);N.edge(u,target,1,w.get(g,0))
 for i,row in enumerate(B):
  for j,b in enumerate(row):
   if b:
    l=int(b==1);edge=bound(i,nodes[j,frozenset([i])],l,1);cells.append((i,j,l,edge))
 N.edge(t,s,nr*nc);want=0
 for i,b in enumerate(bal):
  if b>0:N.edge(ss,i,b);want+=b
  if b<0:N.edge(i,tt,-b)
 opt=N.mincost(ss,tt,want)
 if opt is None:return dict(status='infeasible',stats=stats,**({'certificate':N.certificate(ss,tt,want)} if proof else {}))
 M=[[0]*nc for _ in R]
 for i,j,l,(u,k) in cells:
  e=N.a[u][k];M[i][j]=l+N.a[e[0]][e[1]][2]
 opt+=constant
 assert opt==score(M,groups,weights)
 assert all(l<=sum(row)<=h for row,(l,h) in zip(M,R))
 assert all(l<=sum(col)<=h for col,(l,h) in zip(zip(*M),C))
 assert all(x==2 or x==y for row,mat in zip(B,M) for x,y in zip(row,mat))
 return dict(status='exact',value=opt,world=M,stats=stats,**({'certificate':N.certificate(ss,tt,want)} if proof else {}))

def laminar_flow(B,R,C,groups,weights,network_class=FastNetwork):
 nr,nc=len(R),len(C);wanted=[frozenset(g) for g in groups]
 assert all(g and g<=set(range(nr)) for g in wanted)
 assert len(wanted)==len(weights) and all(w>=0 for w in weights)
 if not laminar(wanted):raise ValueError('crossing groups unsupported by flow tree')
 family=sorted(set(wanted+[frozenset(range(nr))]+[frozenset([i]) for i in range(nr)]),key=lambda g:(len(g),tuple(sorted(g))))
 root=frozenset(range(nr));index={g:k for k,g in enumerate(family)}
 w={g:sum(v for h,v in zip(wanted,weights) if h==g) for g in family}
 parent={g:min((h for h in family if g<h),key=len) for g in family if g!=root}
 col0=nr+len(family)*nc;s=col0+nc;t=s+1;ss=s+2;tt=s+3
 N=network_class(tt+1);bal=[0]*(t+1);cells=[]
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

flow=partial(laminar_flow,network_class=FastNetwork)
legacy_flow=partial(laminar_flow,network_class=LegacyNetwork)

def singleton(B,R,C,G,W,flow_call_budget=256,flow_fn=flow):
 merged={}
 for g,w in zip(G,W):
  if w:merged[frozenset(g)]=merged.get(frozenset(g),0)+w
 G=list(merged);W=[merged[g]for g in G]
 if not G:
  z=flow_fn(B,R,C,[set(range(len(R)))],[0])
  return None if z is None else dict(lower=0,upper=0,world=z[1],flow_calls=1,complete=True)
 lower=0;upper=None;world=None;calls=0
 for g,w in zip(G,W):
  if calls>=flow_call_budget:break
  z=flow_fn(B,R,C,[g],[w]);calls+=1
  if z is None:return None
  lower+=z[0];value=score(z[1],G,W)
  if upper is None or value<upper:upper=value;world=z[1]
 assert upper is None or lower<=upper
 return dict(lower=lower,upper=upper,world=world,flow_calls=calls,complete=calls==len(G))

def minimum_shared_sum(B,R,C,G,W,domain_kind='interval',state_budget=500000,transition_budget=10000000,pattern_budget=1000000,flow_call_budget=256,policy='gated'):
 try:
  B,RS,CS,terms=normalize(B,R,C,G,W,domain_kind)
  if any(type(n)is not int or n<0 for n in (state_budget,transition_budget,pattern_budget,flow_call_budget)):raise ValueError('budgets')
  if policy not in ('gated','flow'):raise ValueError('policy')
 except (ValueError,TypeError,IndexError)as e:return dict(status='invalid',reason=str(e))
 groups=[[i for i in range(len(B))if mask>>i&1]for mask,w in terms]or[[0]];weights=[w for mask,w in terms]or[0]
 intervals=all(ds==tuple(range(ds[0],ds[-1]+1))for ds in RS+CS)
 r=[(ds[0],ds[-1])for ds in RS];c=[(ds[0],ds[-1])for ds in CS]
 estimate=prod(h+1 for l,h in r);fixed=sum(v!=2 for row in B for v in row)/(len(B)*len(B[0]))
 if not intervals or policy=='gated' and(estimate<=128 or fixed>=.5):
  z=domain_dp(B,RS,CS,groups,weights,'set',state_budget,transition_budget,pattern_budget)
  z['selected']='domain_dp_nonconvex'if not intervals else'domain_dp_cheap'
  if z['status']!='bounded_unknown' or not intervals:return z
 z=fold(B,r,c,groups,weights)
 if z['status']=='exact':
  assert verify_world(B,RS,CS,terms,z['world'],z['value']);return dict(status='exact',value=z['value'],world=z['world'],backend='fast_fold')
 if z['status']=='infeasible':return dict(status='infeasible',backend='fast_fold')
 b=singleton(B,r,c,groups,weights,flow_call_budget)
 if b is None:return dict(status='infeasible',backend='fast_singleton')
 if b['upper']is not None and b['lower']==b['upper']:
  assert verify_world(B,RS,CS,terms,b['world'],b['upper']);return dict(status='exact',value=b['upper'],world=b['world'],backend='fast_bounds_match',flow_calls=b['flow_calls'])
 # Preserve a legacy optimal-witness tie as a *second* cheap upper certificate.
 # New shortest-path tie orders must not silently route easy certified cases into huge DP.
 legacy=singleton(B,r,c,groups,weights,flow_call_budget,legacy_flow)
 if legacy is None:return dict(status='infeasible',backend='legacy_tie_infeasible')
 b['lower']=max(b['lower'],legacy['lower'])
 if legacy['upper']is not None and(b['upper']is None or legacy['upper']<b['upper']):b['upper']=legacy['upper'];b['world']=legacy['world']
 if b['upper']is not None and b['lower']==b['upper']:
  assert verify_world(B,RS,CS,terms,b['world'],b['upper']);return dict(status='exact',value=b['upper'],world=b['world'],backend='legacy_tie_certificate',flow_calls=b['flow_calls']+legacy['flow_calls'])
 z=domain_dp(B,RS,CS,groups,weights,'set',state_budget,transition_budget,pattern_budget)
 if z['status']=='bounded_unknown':z.update(lower=b['lower'],upper=b['upper'],world=b['world'],flow_calls=b['flow_calls'])
 if z['status']=='exact':assert b['lower']<=z['value']and(b['upper']is None or z['value']<=b['upper'])
 z['selected']='domain_dp_fallback';return z

def expected_graph(B,R,C,G,W):
 nr,nc=len(B),len(B[0]);groups=[frozenset(g)for g in G];families=[];costs=[];constant=0
 for j in range(nc):
  costs_j=Counter()
  for group,w in zip(groups,W):
   if not w or any(B[i][j]==0 for i in group):continue
   active=frozenset(i for i in group if B[i][j]==2)
   if active:costs_j[active]+=w
   else:constant+=w
  keys=list(costs_j)
  if any(a&b and not a<=b and not b<=a for a in keys for b in keys):raise ValueError('crossing')
  families.append(sorted(set(keys)|{frozenset(range(nr))}|{frozenset([i])for i in range(nr)},key=lambda g:(len(g),tuple(sorted(g)))))
  costs.append(costs_j)
 offsets={};id=nr
 for j,fs in enumerate(families):
  for group in fs:offsets[j,group]=id;id+=1
 col=id;s=col+nc;t=s+1;ss=s+2;tt=s+3;edges=[];bal=[0]*(t+1)
 def edge(u,v,cap,cost=0):edges.append([u,v,cap,cost])
 def lower_edge(u,v,lo,hi):bal[u]-=lo;bal[v]+=lo;edge(u,v,hi-lo)
 for i,(lo,hi)in enumerate(R):lower_edge(s,i,lo,hi)
 root=frozenset(range(nr))
 for j in range(nc):
  lower_edge(col+j,t,*C[j])
  for group in families[j]:
   parent=col+j if group==root else offsets[j,min((g for g in families[j]if group<g),key=len)]
   edge(offsets[j,group],parent,len(group)-1);edge(offsets[j,group],parent,1,costs[j].get(group,0))
 for i in range(nr):
  for j in range(nc):
   if B[i][j]!=0:lower_edge(i,offsets[j,frozenset([i])],int(B[i][j]==1),1)
 edge(t,s,nr*nc);want=0
 for i,b in enumerate(bal):
  if b>0:edge(ss,i,b);want+=b
  elif b<0:edge(i,tt,-b)
 return edges,ss,tt,want,constant

def check_certificate(B,R,C,G,W,result):
 try:
  _,RS,CS,terms=normalize(B,R,C,G,W,'interval');edges,s,t,want,constant=expected_graph(B,R,C,G,W);p=result['certificate']
  if p.get('n')!=t+1 or not verify_network(p)or p['s']!=s or p['t']!=t or p['want']!=want or sorted([x[:4]for x in p['edges']])!=sorted(edges):return False
  if result['status']=='infeasible':return p['kind']=='mincut'
  if result['status']!='exact' or p['kind']!='optimal' or result['value']!=p['cost']+constant:return False
  return verify_world(B,RS,CS,terms,result['world'],result['value'])
 except(KeyError,ValueError,TypeError,IndexError):return False
