"""Exact partial-integer classes for (a op b) op c or c reverse-op (a op b).
Codes v=4: c-mid; v=5: c/mid. Three distinct physical slots0..5.
Old v<=3 keys are returned verbatim from the immutable pinned module.
"""
from itertools import permutations,product
import d12s_integer_plan_classes as old

def plans(n=3):return tuple(abc+(u,v)for abc in permutations(range(n),3)for u in range(4)for v in range(6))
def validate(p):
 if not isinstance(p,(tuple,list))or len(p)!=5 or any(type(x)is not int for x in p)or len(set(p[:3]))!=3 or any(not 0<=x<6 for x in p[:3])or not 0<=p[3]<4 or not 0<=p[4]<6:raise ValueError('extended distinct-slot program required')
def _add(x,y,sign=1):
 out=dict(x)
 for k,v in y.items():out[k]=out.get(k,0)+sign*v
 return{k:v for k,v in out.items()if v}
def _mul(x,y):
 out={}
 for a,b in x.items():
  for c,d in y.items():
   assert not a&c,'restricted grammar cannot repeat a variable factor'
   out[a|c]=out.get(a|c,0)+b*d
 return{k:v for k,v in out.items()if v}
def _binary(left,op,right):
 a,b=left;c,d=right
 if op==0:return _add(_mul(a,d),_mul(c,b)),_mul(b,d)
 if op==1:return _add(_mul(a,d),_mul(c,b),-1),_mul(b,d)
 if op==2:return _mul(a,c),_mul(b,d)
 return _mul(a,d),_mul(b,c)
def rational_key(p):
 validate(p);a,b,c,u,v=p;leaf=lambda i:({1<<i:1},{0:1});mid=_binary(leaf(a),u,leaf(b))
 pair=_binary(mid,v,leaf(c))if v<4 else _binary(leaf(c),1 if v==4 else 3,mid)
 num,den=pair;order=sorted(den.items());sign=1 if order[0][1]>0 else -1
 num=tuple(sorted((m,sign*k)for m,k in num.items()));den=tuple((m,sign*k)for m,k in order)
 if len(den)==1 and den[0][1]==1:return num,den[0][0]
 return('polynomial_denominator',num,den)
def _positive(poly):
 vals=sorted(poly.items());sign=1 if vals[0][1]>0 else -1
 return tuple((m,sign*c)for m,c in vals)
def predicate(divisor,dividend):
 den=_positive(divisor);num=_positive(dividend)
 if len(den)==1 and den[0][1]==1:return('nonzero_monomial_divides_polynomial',den[0][0],num)
 return('nonzero_polynomial_divides_polynomial',den,num)
def domain_key(p):
 validate(p);a,b,c,u,v=p
 if v<=3:return old.domain_key(p)
 if v==4:return old.domain_key((a,b,c,u,0))
 if u==3:
  atoms={predicate({1<<b:1},{1<<a:1}),predicate({1<<a:1},{(1<<b)|(1<<c):1})}
  return('and',tuple(sorted(atoms)))
 if u==0:mid={1<<a:1,1<<b:1}
 elif u==1:mid={1<<a:1,1<<b:-1}
 else:mid={(1<<a)|(1<<b):1}
 return predicate(mid,{1<<c:1})
def key(p):
 validate(p)
 return old.key(p)if p[4]<=3 else(rational_key(p),domain_key(p))
def defined(d,ns):
 if d[0]=='and':return all(defined(a,ns)for a in d[1])
 if d[0]=='nonzero_polynomial_divides_polynomial':
  divisor=old.polynomial(d[1],ns);return divisor!=0 and old.polynomial(d[2],ns)%divisor==0
 return old.defined(d,ns)
def derivation(p):
 validate(p);u,v=p[3:]
 if v<=3:return old.derivation(p)
 if v==4:return 'Integer subtraction c-mid adds no definedness constraint after the first exact operation.'
 if u==3:return 'c/(a/b): b!=0 and b|a; require a!=0 and (a/b)|c, equivalent to a|bc given b|a. No division cancellation discards these premises.'
 return 'c/mid: first +,-,* is integer; require its polynomial nonzero and dividing c. Divisibility is unchanged by a global minus sign.'
