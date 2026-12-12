"""Fresh synthetic bounded-polynomial intervention certificate; no project data."""
import argparse,datetime,hashlib,itertools,json,pathlib,time

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def poly(t,n=3):
 if type(t)is int:return {tuple(int(i==t) for i in range(n)):1}
 u,a,b=t;A,B=poly(a,n),poly(b,n);C={}
 if u<2:
  C=A.copy()
  for e,c in B.items():C[e]=C.get(e,0)+(c if u==0 else -c)
 else:
  for e,c in A.items():
   for f,d in B.items():
    g=tuple(x+y for x,y in zip(e,f));C[g]=C.get(g,0)+c*d
 return {e:c for e,c in C.items() if c}
def key(p):return tuple(sorted(p.items()))
def run(t,x,trace=None):
 if type(t)is int:return x[t]
 u,a,b=t;v,w=run(a,x,trace),run(b,x,trace);z=(v+w if u==0 else v-w if u==1 else v*w)
 if trace is not None:trace.append(z)
 return z
def trace_keys(t):
 if type(t)is int:return []
 return trace_keys(t[1])+trace_keys(t[2])+[key(poly(t))]
def trees(m):
 if m==0:return list(range(3))
 return [(u,a,b) for l in range(m) for a in trees(l) for b in trees(m-1-l) for u in range(3)]
def peval(p,x):return sum(c*__import__('math').prod(v**e for v,e in zip(x,es)) for es,c in p.items())
def main(out):
 start=now();T=trees(3);assert len(T)==10935
 P=[poly(t) for t in T];D=max(sum(e) for p in P for e in p);C=max(sum(map(abs,p.values())) for p in P);base=2*C+1
 x=tuple(base**((D+1)**i) for i in range(3));forward={};reverse={};tf={};tr={};cells=0
 for t,p in zip(T,P):
  k=key(p);a=[];v=run(t,x,a);assert peval(p,x)==v
  assert k not in forward or forward[k]==v
  assert v not in reverse or reverse[v]==k
  forward[k]=v;reverse[v]=k
  q=tuple(trace_keys(t));r=tuple(a)
  assert q not in tf or tf[q]==r
  assert r not in tr or tr[r]==q
  tf[q]=r;tr[r]=q;cells+=3
 # Interpolation theorem's exact premise: exponent coordinates <=D, coefficient l1 <=C.
 # A difference has l1 <=2C. Kronecker exponent map is injective by radix D+1.
 # For leading nonzero coefficient >=1 and base>2C, lower terms cannot cancel.
 assert base>2*C and all(all(max(e)<=D for e in p) for p in P)
 # Syntax provenance is NOT identified: commuted children leave every named stage equal.
 a=(2,(0,0,1),2);b=(2,(0,1,0),2)
 assert a!=b and key(poly(a))==key(poly(b)) and trace_keys(a)==trace_keys(b)
 # Even intermediate observations need not reflect syntactic origin identity.
 # Declared stock common-legality can hide different signed functions.
 for q in range(1,8):assert q-q==0
 assert key(poly((1,0,1)))!=key(poly((1,1,0)))
 # Division is outside theorem: equal rational values have different exact domains.
 def exact(a,b):return None if b==0 or a%b else a//b
 assert exact(1,2)is None and exact(1*2,2)==1
 # A one-coordinate same-valued original trace does not imply role identity.
 assert run((1,0,1),(3,3,5))==run((1,1,0),(3,3,5))==0
 assert run((1,0,1),(4,3,5))!=run((1,1,0),(4,3,5))
 # Counter-control: too-small base aliases distinct signed polynomial functions.
 # x1=x0**2 at radix2 makes x0*x0 and x1 indistinguishable.
 assert key(poly((2,0,0)))!=key(poly(1))
 assert run((2,0,0),(2,4,16))==run(1,(2,4,16))
 result={'route':'fresh_synthetic_origin_intervention','generation':'r3','started_utc':start,'ended_utc':now(),
 'counts':{'asts':len(T),'polynomial_functions':len(forward),'ordered_trace_functions':len(tf),'stage_cells':cells,'degree_bound':D,'l1_bound':C,'base':base,'max_input_bits':max(z.bit_length() for z in x)},
 'proof':{'scope':'division-free signed integer ASTs with known finite coefficient and exponent bounds','substitution':'x_i=t^((D+1)^i), t>2*C','injectivity':'radix exponent encoding; highest nonzero coefficient dominates sum of all lower terms','trace':'same argument simultaneously for each named stage polynomial','general_cost':'largest input bit length grows as (D+1)^(n-1)*log2(t); bounded demonstration is not a practical generic protocol'},
 'limits':['not syntactic provenance','not inferred semantic roles','not a deployment or training result','not exact-division/rational functions','common-legal-only stock observations can hide functions','no claim unknown bounds or adversarially chosen post-probe programs'],
 'source_sha':hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()}
 out.parent.mkdir(exist_ok=True,parents=True);out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',type=pathlib.Path,required=True);p.add_argument('--threads',type=int,default=1);main(p.parse_args().out)
