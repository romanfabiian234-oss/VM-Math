"""Validated exact-or-bounded prototype; typed finite inputs, never a language parser."""
from math import prod
from cmp61s_partial_compile import solve as folded
from cmp61s_cert_router import certificate
from cmp61s_crossing_dp import solve as dp

def validate(B,R,C,G,W):
 if not isinstance(B,(list,tuple)) or not B or not B[0]:raise ValueError('board must be nonempty')
 nr,nc=len(B),len(B[0])
 if any(len(row)!=nc or any(type(x) is not int or x not in (0,1,2) for x in row) for row in B):raise ValueError('board must be rectangular ternary integer cells')
 if len(R)!=nr or len(C)!=nc:raise ValueError('quota dimensions do not match board')
 for quotas,limit in [(R,nc),(C,nr)]:
  if any(len(q)!=2 or any(type(x) is not int for x in q) or not 0<=q[0]<=q[1]<=limit for q in quotas):raise ValueError('invalid degree interval')
 if not G or len(G)!=len(W):raise ValueError('one nonnegative weight per nonempty group required')
 if any(not g or any(type(i) is not int or not 0<=i<nr for i in g) for g in G):raise ValueError('group index outside row domain')
 if any(type(w) is not int or w<0 for w in W):raise ValueError('weights must be nonnegative integers')
 return [sorted(set(g)) for g in G]

def minimum_shared_sum(B,R,C,G,W,state_budget=500000):
 try:G=validate(B,R,C,G,W)
 except (ValueError,TypeError,IndexError) as e:return dict(status='invalid',reason=str(e))
 if type(state_budget) is not int or state_budget<0:return dict(status='invalid',reason='state_budget must be a nonnegative integer')
 z=folded(B,R,C,G,W)
 if z['status']=='exact':return dict(status='exact',value=z['value'],world=z['world'],backend='fixed_cell_laminar_flow')
 if z['status']=='infeasible':return dict(status='infeasible',backend='fixed_cell_laminar_flow')
 z=certificate(B,R,C,G,W,'single')
 if z is None:return dict(status='infeasible',backend='single_group_flow')
 lower,upper,world,calls=z
 if lower==upper:return dict(status='exact',value=lower,world=world,backend='single_group_bounds_match')
 # Upper bound on count-state cardinality; a refusal is not an infeasibility result.
 estimate=prod(h+1 for l,h in R)
 if estimate>state_budget:return dict(status='bounded_unknown',lower=lower,upper=upper,world=world,backend='single_group_bounds',reason='count_state_memory_guard',count_state_upper_bound=estimate,state_budget=state_budget)
 z=dp(B,R,C,G,W)
 return dict(status='infeasible',backend='exact_count_dp') if z is None else dict(status='exact',value=z[0],world=z[1],backend='exact_count_dp')
