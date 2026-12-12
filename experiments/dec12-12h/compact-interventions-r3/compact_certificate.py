"""Finite positive-world tradeoff for a fixed bounded polynomial catalogue."""
import argparse,datetime,hashlib,itertools,json,pathlib,random
import origin_catalogue as A

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def main(out):
 start=now(); reps={A.key(A.poly(t)):t for t in A.trees(3)};keys=sorted(reps);trees=[reps[k] for k in keys];assert len(keys)==1010
 def values(x):return [A.run(t,x) for t in trees]
 def collision(x):
  seen={}
  for i,t in enumerate(trees):
   v=A.run(t,x)
   if v in seen:return [seen[v],i]
   seen[v]=i
  return None
 # Explicit finite lower-bound universe chosen before outcomes: all positive max<=32.
 # Equal input coordinates cannot separate signed coordinate differences from zero.
 # S3 catalogue closure makes sorted distinct worlds sufficient; verify closure exactly.
 for perm in itertools.permutations(range(3)):
  for k in keys:
   q=tuple(sorted((tuple(e[i] for i in perm),c) for e,c in k));assert q in reps
 certificate=[]
 for x in itertools.combinations(range(1,33),3):
  p=collision(x);assert p is not None,'lower-bound claim fails; preserve job and revise scientifically'
  assert keys[p[0]]!=keys[p[1]] and A.run(trees[p[0]],x)==A.run(trees[p[1]],x)
  certificate.append([x,p])
 # Predeclared small display family and order: prime triples, all 6 orientations.
 # Search is constructive mathematics, not prediction/metric selection.
 family=[]
 for x in [(5,7,11),(7,11,13),(11,13,17),(13,17,19),(17,19,23),(19,23,29)]:
  family.extend(itertools.permutations(x))
 vec=[values(x) for x in family];chosen=None
 for i in range(len(family)):
  for j in range(i+1,len(family)):
   if len(set(zip(vec[i],vec[j])))==len(keys):chosen=(i,j);break
  if chosen is not None:break
 # Record failure rather than silently increasing the family or changing the lower bound.
 two=None
 if chosen is not None:
  xs=[family[i] for i in chosen];two={'worlds':xs,'max_input':max(map(max,xs)),'unique_codes':len(set(zip(*(vec[i] for i in chosen))))}
 # Independent direct AST and coefficient evaluations on all candidate worlds.
 for x,v in zip(family,vec):
  assert all(A.peval(dict(k),x)==z for k,z in zip(keys,v))
 cpath=out.with_suffix('.certificate.json');cpath.write_text(json.dumps({'catalogue_keys':keys,'reps':trees,'failures':certificate},separators=(',',':'))+'\n')
 result={'route':'fresh_finite_positive_intervention_tradeoff','generation':'r3','started_utc':start,'ended_utc':now(),'counts':{'functions':len(keys),'sorted_distinct_worlds_excluded':len(certificate),'max_input_lower_universe':32,'candidate_worlds':len(family),'direct_poly_crosschecks':len(family)*len(keys)},'two_world_construction':two,'certificate_sha':hashlib.sha256(cpath.read_bytes()).hexdigest(),'source_sha':hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),'limits':['finite lower bound only max input<=32','candidate family fixed before outcomes but successful construction selected mathematically','not a global minimum maximum-input claim','unrestricted signed intermediate arithmetic, no division','function classes not syntax or language meanings']}
 out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',type=pathlib.Path,required=True);p.add_argument('--threads',type=int,default=1);main(p.parse_args().out)
