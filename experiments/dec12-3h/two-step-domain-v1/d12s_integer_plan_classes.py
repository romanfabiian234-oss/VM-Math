"""Universal keys for two operations on three distinct integer-valued physical slots.
The value is a rational function; the definedness domain preserves exact integer
intermediates and nonzero denominators. Restricted grammar, not general algebra.
"""
from itertools import permutations,product

def plans(n=3):return tuple(p+ops for p in permutations(range(n),3)for ops in product(range(4),repeat=2))
def validate(p):
 if not isinstance(p,(tuple,list))or len(p)!=5 or any(type(x)is not int for x in p)or len(set(p[:3]))!=3 or any(not 0<=x<6 for x in p[:3])or any(not 0<=x<4 for x in p[3:]):raise ValueError('three distinct physical slots0..5 and two operation codes0..3 required')
def _add(a,b,sign=1):
 d=dict(a)
 for mask,c in b.items():d[mask]=d.get(mask,0)+sign*c
 return {m:c for m,c in d.items()if c}
def _times(a,b):
 d={}
 for m,c in a.items():
  for k,v in b.items():
   assert not m&k,'this grammar has no repeated variables in multiplication'
   d[m|k]=d.get(m|k,0)+c*v
 return {m:c for m,c in d.items()if c}
def _binary(a,op,b):
 x,d=a;y,e=b
 if op in(0,1):return _add(_times(x,{e:1}),_times(y,{d:1}),1 if op==0 else -1),d|e
 if op==2:return _times(x,y),d|e
 assert len(y)==1 and next(iter(y.values()))==1
 return _times(x,{e:1}),d|next(iter(y))
def rational_key(p):
 validate(p);a,b,c,u,v=p
 num,den=_binary(_binary(({1<<a:1},0),u,({1<<b:1},0)),v,({1<<c:1},0))
 assert not any(all(mask>>i&1 for mask in num)for i in range(6)if den>>i&1),'no common variable factor'
 return tuple(sorted(num.items())),den

def domain_key(p):
 validate(p);a,b,c,u,v=p
 if v==3:
  if u==3:den=(1<<b)|(1<<c);num={1<<a:1}
  elif u==2:den=1<<c;num={(1<<a)|(1<<b):1}
  else:den=1<<c;num={1<<a:1,1<<b:1 if u==0 else -1}
 elif u==3:den=1<<b;num={1<<a:1}
 else:return('all_integers',)
 # q divides p iff q divides -p; no other unproved divisibility normalization.
 signed=sorted(num.items());sign=1 if signed[0][1]>0 else -1
 return('nonzero_monomial_divides_polynomial',den,tuple((m,sign*c)for m,c in signed))
def key(p):return rational_key(p),domain_key(p)
def polynomial(poly,ns):
 total=0
 for mask,c in poly:
  value=c
  for i,x in enumerate(ns):
   if mask>>i&1:value*=x
  total+=value
 return total

def defined(domain,ns):
 if domain==('all_integers',):return True
 _,den,poly=domain;divisor=polynomial(((den,1),),ns)
 return divisor!=0 and polynomial(poly,ns)%divisor==0

def derivation(p):
 validate(p);u,v=p[3:]
 if u==3 and v==3:return 'For nonzero b,c: b|a and c|(a/b) iff bc|a; signed integers and zero numerator allowed.'
 if v==3:return 'First +,-,* always integer; exact final division iff c!=0 and c divides the first polynomial.'
 if u==3:return 'Exact first division iff b!=0 and b|a; later +,-,* preserves integer type.'
 return 'Both operations +,-,* are total on signed integers.'
