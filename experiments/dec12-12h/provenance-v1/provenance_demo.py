"""Small stdlib-only reproduction of numeric-value aliasing, not a language parser.

This kernel mirrors the relevant resolver contract: an equation literal is a
visible quantity or prior register when exactly one numeric-value origin is
known, otherwise an opaque constant. It does not certify semantic reference.
Original synthetic stories only. Never eval untrusted expressions.
"""
import ast,re,json
from collections import defaultdict
from fractions import Fraction

OPS={ast.Add:0,ast.Sub:1,ast.Mult:2,ast.Div:3}
NUM=re.compile(r'(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)\Z')
def operation(a,u,b):
 if u==0:return a+b
 if u==1:return a-b
 if u==2:return a*b
 if not b:raise ValueError('zero division')
 return a/b

def numeric_resolve(values,steps):
 env=defaultdict(list)
 for j,v in enumerate(values):env[Fraction(v)].append(('p',j))
 gates=[]
 for step in steps:
  expr,rhs=map(str.strip,step.split('='));root=ast.parse(expr,mode='eval').body
  def visit(node):
   if type(node)is ast.Constant and type(node.value)in(int,float):
    token=ast.get_source_segment(expr,node)
    if not NUM.fullmatch(token):raise ValueError('unsigned numeric literal required')
    v=Fraction(token)
    if len(env[v])>1:raise ValueError('ambiguous numeric origins')
    return (env[v][0]if env[v]else('k',str(v))),v
   if type(node)is not ast.BinOp or type(node.op)not in OPS:raise ValueError('binary arithmetic only')
   l,a=visit(node.left);r,b=visit(node.right);op=OPS[type(node.op)];v=operation(a,op,b);ref=('r',len(gates));gates.append((l,r,op));return ref,v
  ref,v=visit(root)
  if ref[0]!='r'or not NUM.fullmatch(rhs)or v!=Fraction(rhs):raise ValueError('marked arithmetic mismatch')
  env[v].append(ref)
 return gates

def replay(values,gates):
 registers=[]
 def resolve(ref):
  tag,index=ref
  return Fraction(values[index])if tag=='p'else Fraction(index)if tag=='k'else registers[index]
 for left,right,op in gates:registers.append(operation(resolve(left),op,resolve(right)))
 return registers[-1]

def occurrence_pairs(gates):
 """Independent first-path-divergence LCA; repeated physical leaves unlabelled."""
 paths=defaultdict(list);operators={}
 def walk(ref,path):
  tag,index=ref
  if tag=='p':paths[index].append(path)
  elif tag=='r':
   left,right,op=gates[index];operators[path]=op;walk(left,path+(0,));walk(right,path+(1,))
 walk(('r',len(gates)-1),());unique=sorted(i for i,v in paths.items()if len(v)==1);out={}
 for k,i in enumerate(unique):
  for j in unique[k+1:]:
   a,b=paths[i][0],paths[j][0];d=0
   while a[d]==b[d]:d+=1
   op=operators[a[:d]]
   if a[d]==1:op={1:4,3:5}.get(op,op)
   out[i,j]=(op,int(len(a)==len(b)==d+1))
 return out

CASES=(
 dict(id='duration_vs_word_multiplier',story='A counter starts with 10 tokens. It gains one token each day for 3 days. Its total is then tripled. How many tokens does it have?',values=('10','3'),steps=('10+1=11','11+1=12','12+1=13','13*3=39'),pair=(0,1),changed=('10','4'),original_semantic=Fraction(39),changed_semantic=Fraction(42)),
 dict(id='percentage_unit_vs_computed_register',story='A class has 200 students. 50% of them are boys. Exactly 20 students wear hats. What percentage of all students wear hats?',values=('200','1/2','20'),steps=('200*.5=100','20/200=.1','.1*100=10'),pair=(1,2),changed=('200','1/4','20'),original_semantic=Fraction(10),changed_semantic=Fraction(10)),
)
def demonstrations():
 out=[]
 for c in CASES:
  g=numeric_resolve(c['values'],c['steps']);labels=occurrence_pairs(g);original=replay(c['values'],g);changed=replay(c['changed'],g)
  assert original==c['original_semantic']and labels[c['pair']]==(2,0)and changed!=c['changed_semantic']
  out.append(dict(id=c['id'],original_arithmetic_correct=True,false_physical_pair=list(c['pair']),extracted_operator='multiply',extracted_direct=False,original_answer=str(original),changed_compiled=str(changed),changed_semantic=str(c['changed_semantic'])))
 return out
if __name__=='__main__':print(json.dumps(dict(scope='Two original synthetic counterexamples, not a prevalence or model accuracy estimate.',cases=demonstrations()),indent=2))
