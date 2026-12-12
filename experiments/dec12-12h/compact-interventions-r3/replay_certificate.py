"""Independent postfix/univariate certificate replay, no discovery-module imports."""
import argparse,datetime,hashlib,itertools,json,pathlib
CERTIFICATE=None
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def clean(d):return tuple(sorted((k,v) for k,v in d.items() if v))
def combine(u,a,b):
 d=dict(a)
 if u!=2:
  for k,v in b:d[k]=d.get(k,0)+(v if u==0 else -v)
 else:
  d={}
  for k,v in a:
   for j,w in b:d[k+j]=d.get(k+j,0)+v*w
 return clean(d)
def eval_tree(t,x):
 if type(t)is int:return x[t]
 u,l,r=t;a=eval_tree(l,x);b=eval_tree(r,x);return [a+b,a-b,a*b][u]
def main(out):
 start=stamp();p=CERTIFICATE;assert hashlib.sha256(p.read_bytes()).hexdigest()=='633de214b4f7dff07d528510bbb4cc29199f48cb8aa33e584f6928914b41f3ad';C=json.loads(p.read_text())
 # Independently enumerate all valid seven-token postfix shapes.
 masks=[]
 for ops in itertools.combinations(range(7),3):
  depth=0;valid=True
  for i in range(7):
   if i in ops:
    if depth<2:valid=False;break
    depth-=1
   else:depth+=1
  if valid and depth==1:masks.append(ops)
 assert len(masks)==5
 classes=set();asts=0
 for ops in masks:
  for leafs in itertools.product(range(3),repeat=4):
   for codes in itertools.product(range(3),repeat=3):
    s=[];i=j=0
    for pos in range(7):
     if pos not in ops:s.append(((5**leafs[i],1),));i+=1
     else:
      b=s.pop();a=s.pop();s.append(combine(codes[j],a,b));j+=1
    assert len(s)==1;classes.add(s[0]);asts+=1
 assert asts==10935 and len(classes)==1010
 listed=[]
 for key,t in zip(C['catalogue_keys'],C['reps']):
  z=clean({e[0]+5*e[1]+25*e[2]:c for e,c in key});listed.append(z)
 assert set(listed)==classes and len(listed)==len(classes)
 assert max(sum(abs(v) for k,v in c) for c in classes)==4
 wanted=set(itertools.combinations(range(1,33),3));seen=set()
 for x,(i,j) in C['failures']:
  x=tuple(x);assert x in wanted and x not in seen;seen.add(x)
  assert i!=j and listed[i]!=listed[j] and eval_tree(C['reps'][i],x)==eval_tree(C['reps'][j],x)
 assert seen==wanted
 # Verify variable permutation closure by radix-decoding univariate exponents.
 for perm in itertools.permutations(range(3)):
  for c in classes:
   d={}
   for e,v in c:
    es=(e%5,(e//5)%5,e//25);assert sum(es)<=4
    f=sum(es[perm[i]]*5**i for i in range(3));d[f]=v
   assert clean(d) in classes
 # Repeated inputs cannot distinguish zero from a coordinate difference.
 assert () in classes
 for i,j in itertools.combinations(range(3),2):assert clean({5**i:1,5**j:-1}) in classes
 worlds=((5,7,11),(7,13,11));codes=[tuple(eval_tree(t,x) for x in worlds) for t in C['reps']]
 assert len(set(codes))==1010
 by=[]
 for k in range(2):
  counts={}
  for c in codes:counts[c[k]]=counts.get(c[k],0)+1
  by.append(sum(v*(v-1)//2 for v in counts.values()))
 assert min(by)>0
 result={'route':'independent_postfix_compact_certificate_replay','generation':'r3','started_utc':start,'ended_utc':stamp(),'counts':{'asts':asts,'univariate_polynomial_classes':len(classes),'lower_bound_certificates':len(seen),'s3_closure_cells':6*len(classes),'two_world_codes':len(set(codes)),'distance1_pairs_by_erased_coordinate':by},'theorem':'At any maximum positive physical input M between13 and32, exactly two noiseless terminal queries are necessary and sufficient for this fixed1010-function catalogue. No syntax/semantic origin guarantee.','limits':['no global minimum max-input proof','minimum Hamming distance1; no arbitrary one-error correction or one-erasure recovery','signed intermediate values; not stock','no division or unknown larger programme family']}
 out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',type=pathlib.Path,required=True);p.add_argument('--threads',type=int,default=1);p.add_argument('--certificate',type=pathlib.Path,required=True);a=p.parse_args();CERTIFICATE=a.certificate;main(a.out)
