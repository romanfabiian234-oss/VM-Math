"""Experimental exact count DP with carry-free packed integer state keys.
No routing, arithmetic meaning or per-stage budget changes. Not promoted.
"""
from math import prod
from d12s_witness_optin import normalize,verify_world,fold,singleton,legacy_flow

def domain_dp(B,R,C,G,W,domain_kind='interval',state_budget=500000,transition_budget=10000000,pattern_budget=1000000):
 try:
  if any(type(n)is not int or n<0 for n in(state_budget,transition_budget,pattern_budget)):raise ValueError('nonnegative integer budgets')
  B,RS,CS,terms=normalize(B,R,C,G,W,domain_kind)
 except(ValueError,TypeError,IndexError)as e:return dict(status='invalid',reason=str(e))
 nr,nc=len(B),len(B[0]);unknown=lambda reason,**kw:dict(status='bounded_unknown',lower=0,upper=None,world=None,reason=reason,**kw)
 width=(nc+1).bit_length();shifts=[width*i for i in range(nr)];field=(1<<width)-1;patterns=[];pattern_visits=0
 for j in range(nc):
  ones=sum((B[i][j]==1)<<i for i in range(nr));free=[i for i in range(nr)if B[i][j]==2]
  if pattern_visits+(1<<len(free))>pattern_budget:return unknown('pattern_budget',pattern_visits=pattern_visits)
  ps=[]
  for v in range(1<<len(free)):
   pattern_visits+=1;mask=ones|sum(((v>>k)&1)<<i for k,i in enumerate(free))
   if mask.bit_count()in CS[j]:ps.append((sum(((mask>>i)&1)<<shifts[i]for i in range(nr)),sum(w for g,w in terms if mask&g==g),mask))
  if not ps:return dict(status='infeasible',backend='domain_dp',proof='no_legal_column',column=j)
  patterns.append(ps)
 order=sorted(range(nc),key=lambda j:(len(patterns[j]),j));patterns=[patterns[j]for j in order]
 reachable=[[1]*nr for _ in range(nc+1)]
 for j in range(nc-1,-1,-1):
  for i,shift in enumerate(shifts):
   bits={(p[0]>>shift)&1 for p in patterns[j]};z=reachable[j+1][i];reachable[j][i]=(z if 0 in bits else 0)|(z<<1 if 1 in bits else 0)
 viable=[[0]*nr for _ in range(nc+1)]
 for j in range(nc+1):
  for i in range(nr):viable[j][i]=sum(1<<count for count in range(nc+1)if any(v>=count and(reachable[j][i]>>(v-count))&1 for v in RS[i]))
 if any(not x&1 for x in viable[0]):return dict(status='infeasible',backend='domain_dp',proof='row_domain_impossible')
 states={0:(0,0)};trans=0;peak=1
 for j,ps in enumerate(patterns):
  nxt={};checks=list(zip(shifts,viable[j+1]))
  for counts,(cost,path)in states.items():
   for increment,c,mask in ps:
    trans+=1
    if trans>transition_budget:return unknown('transition_budget',transitions=trans,peak_states=peak)
    # Every field count <= processed columns <= nc < 2**width: no carry.
    new=counts+increment
    for shift,allowed in checks:
     if not(allowed>>((new>>shift)&field))&1:break
    else:
     cand=cost+c
     if new not in nxt or cand<nxt[new][0]:nxt[new]=(cand,path|(mask<<(nr*order[j])))
     if len(nxt)>state_budget:return unknown('state_budget',transitions=trans,peak_states=len(nxt))
  states=nxt;peak=max(peak,len(states))
  if not states:return dict(status='infeasible',backend='domain_dp',proof='exhausted_exact_states',transitions=trans,peak_states=peak)
 value,path=min(states.values());world=[[path>>(nr*j+i)&1 for j in range(nc)]for i in range(nr)]
 assert verify_world(B,RS,CS,terms,world,value)
 return dict(status='exact',value=value,world=world,backend='domain_dp',transitions=trans,peak_states=peak,pattern_visits=pattern_visits)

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
